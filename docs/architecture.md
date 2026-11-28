# Architecture, Packaging, Model Families, & Workflows

`nonlocally/operator` (`nlop`) separates its zero-dependency control plane, workflow registry, and reward protocol from optional GPU/training dependencies so CPU tools, tests, and reward servers start cleanly without `torch`, `transformers`, `peft`, or `vllm`.

---

## 1. Package Layout & Pure-Stdlib Import Boundary

```text
src/nlop/
├── __init__.py            # PEP-562 lazy public exports (__version__ = "0.1.0")
├── telemetry.py           # OptionalWandbLogger (None defaults) + atomic JSON/JSONL writers
├── data.py                # JSONL dataset/curriculum loaders, assistant_token_labels, cuda_batch
├── inkling.py             # Inkling constants, chat/SFT rendering, safetensors HF<->vLLM remapping
├── model_families.py      # ModelFamilyAdapter registry, MoERoutingLayout, parsers, FP8/vLLM helpers
├── workflows.py           # Explicit shared workflow registry & nlop-workflows CLI
├── rewards/
│   ├── __init__.py        # Public exports for RewardServer, ControlProbe, clients, faults
│   ├── protocol.py        # nlop-reward-v1 strict JSON, canonical_digest, faults, ControlProbe
│   ├── server.py          # RewardServer (~107-line facade in 1022-line server/spool/CLI module)
│   └── client.py          # Fail-closed RewardHTTPClient, SpoolRewardBackend, InProcessRewardBackend
├── sft_lora/
│   └── train.py           # 1-GPU SFT/RFT (nlop-sft)
├── rl_lora/
│   ├── r3.py              # CheckpointSafeR3 (sigmoid+softmax, uint16, use_reentrant=False)
│   ├── loss.py            # normalized_advantages, clipped_policy_loss
│   ├── vllm_backend.py    # MoERoutingLayout codecs, R3 bijections, TIS/MIS, parity gate
│   ├── vllm_worker.py     # Persistent loopback VLLMGRPOEngine (/health, /generate, /probe, /shutdown)
│   ├── vllm_train.py      # 2-GPU split Online Dr. GRPO (nlop-rl-vllm)
│   ├── train.py           # 1-GPU synchronous GRPO + R3 (nlop-rl)
│   ├── transport.py       # Atomic spool reward transport
│   └── checkpoint.py      # Atomic step-boundary PEFT checkpoint save/load/inspect
└── node_lora/
    ├── __init__.py        # PEP-562 lazy exports (74 symbols)
    ├── glm5_patches.py    # GLM-5.3 KDA mem-efficient patch, strict effort, BF16 vLLM export
    ├── inkling2_patches.py# NVFP4/MXFP8 torch._grouped_mm, FP32 slot-scatter, Q-tiled Attn, chunked lm_head
    ├── fsdp_loader.py     # NodeModelLoaderSpec, granular FSDP2, streaming loader, RefAdapterSwapper
    ├── fsdp_sft.py        # DP=world_size FSDP2 SFT/RFT (nlop-node-sft)
    ├── fsdp_grpo.py       # Split-node TP_inf+FSDP_train Online Dr. GRPO (nlop-node-grpo)
    └── vllm_rust_client.py# Loopback-guarded vllm/vllm-rs HTTP client, uint16 routed experts, hot-reload
```

### Packaging (`pyproject.toml`) & Non-Shadowing Guarantee

- **Distribution & Import Name**: Distribution `nonlocally-operator` (`version = "0.1.0"`, `license = "MIT"`, `requires-python = ">=3.11"`) packages `nlop` from `src/nlop/`. Importing `nlop` never shadows Python's stdlib `import operator`.
- **Zero Base Runtime Dependencies**: `dependencies = []` in `pyproject.toml`. Optional extras are:
  - `[train]`: `transformers>=4.57,<6`, `peft>=0.17,<0.20`, `accelerate>=1.10,<2`, `wandb>=0.20,<1`, `Pillow>=10,<14`, `safetensors>=0.5,<1`
  - `[dev]`: `pytest>=8,<10`, `ruff>=0.11,<1`, `build>=1.2,<2`
  - `[examples]`: `numpy>=1.26`
- **PEP-562 Lazy Exports**: `src/nlop/__init__.py` maps 141 lazy exports in `_LAZY_EXPORTS` (`142` total public attributes in `__all__` including `__version__`) and resolves them on first access via `__getattr__` / `importlib.import_module`.
- **CPU CLI Pre-Parsing**: Trainer `main()` entrypoints (`nlop.sft_lora.train`, `nlop.rl_lora.train`, `nlop.rl_lora.vllm_train`, `nlop.node_lora.fsdp_sft`, `nlop.node_lora.fsdp_grpo`) parse `argparse` flags before importing ML stacks, so `--help` and argument validation work in CPU-only environments.

---

## 2. Explicit Workflow Registry (`nlop.workflows`)

`nlop.workflows` defines the `Workflow` dataclass and `WORKFLOWS` registry (`workflow(name)` and `list_workflows(*, kind=None)`), exposed via `nlop-workflows`:

```bash
nlop-workflows --list
nlop-workflows --kind rl
nlop-workflows --workflow node_online_grpo --json
```

| Workflow ID | Kind | Total GPUs | Module | Entrypoint | Primary Artifacts |
|---|---|---:|---|---|---|
| `sft_lora` | `sft` | 1 | `nlop.sft_lora.train` | `python -m nlop.sft_lora.train` | `config.json`, `run.json`, `metrics.json`, `metrics-summary.json`, `samples.json`, `adapter/`, `adapter-vllm/` |
| `rl_lora` | `rl` | 1 | `nlop.rl_lora.train` | `python -m nlop.rl_lora.train` | `config.json`, `run.json`, `metrics.json`, `rollouts/step-*.json`, `checkpoints/step-*/`, `validation-probe.json`, `adapter/`, `adapter-vllm/` |
| `online_grpo` | `rl` | 2 | `nlop.rl_lora.vllm_train` | `python -m nlop.rl_lora.vllm_train` | `config.json`, `grpo_metrics.jsonl`, `grpo_summary.json`, `checkpoints/step-*/`, `checkpoint-latest.json`, `adapter/`, `adapter-vllm/` |
| `node_sft_rft` | `sft` | 8 | `nlop.node_lora.fsdp_sft` | `torchrun --standalone --nproc_per_node=8 -m nlop.node_lora.fsdp_sft` | `config.json`, `metrics.json`, `metrics-summary.json`, `adapter/`, `adapter-vllm/` |
| `node_online_grpo` | `rl` | 8 | `nlop.node_lora.fsdp_grpo` | `torchrun --standalone --nproc_per_node=6 -m nlop.node_lora.fsdp_grpo` | `config.json`, `grpo_metrics.jsonl`, `grpo_summary.json`, `checkpoints/step-*/`, `checkpoint-latest.json`, `adapter/`, `adapter-vllm/` |
| `reward_server` | `reward` | 0 | `nlop.rewards.server` | `python -m nlop.rewards.server` | `GET /health`, `POST /score` |

> **Split-Node GPU Note**: `WORKFLOWS["node_online_grpo"]` allocates `gpus=8` total with `--nproc_per_node=6` as the default `TP2+FSDP6` launch (2 GPUs running the vLLM/vllm-rs rollout server + 6 FSDP2 training ranks). For `TP4+FSDP4`, launch `torchrun` with `--nproc_per_node=4` alongside a `TP=4` rollout server. `node_sft_rft` also supports `4×GPU` runs (`--nproc_per_node=4`).

---

## 3. Model Family Registry & MoE Layouts (`nlop.model_families` & `nlop.inkling`)

`MODEL_FAMILIES` lists `("auto", "inkling2_loop", "qwen3_5", "qwen3_5_moe", "glm5_next", "inkling2")`, backed by `MODEL_FAMILY_REGISTRY` (`ModelFamilyAdapter` / `ModelFamilyProtocol`).

### Registered Adapters & `MoERoutingLayout` Presets

| Family Key | Preset `MoERoutingLayout` | Layers / Looped Visits | Experts / Top-$k$ | Routed-Expert Dtype | Execution Scope |
|---|---|---|---:|---|---|
| `inkling2_loop` | `INKLING2_MINI_LAYOUT` | 24L (`6..18` × 3 = 48 visits) | 128E / 8 | `uint8` | 1–2 GPU `sft_lora` / `rl_lora` / `online_grpo` |
| `qwen3_5` | `None` (dense GDN+FA) | Dense | — | — | 1–2 GPU `sft_lora` / `rl_lora` / `online_grpo` |
| `qwen3_5_moe` | `QWEN35_MOE_35B_LAYOUT` | 40L (1 pass) | 256E / 8 | `uint8` | 1–2 GPU `sft_lora` / `rl_lora` / `online_grpo` |
| `glm5_next` | `GLM5_FLASH_LAYOUT` | 45L (3 dense + 42 MoE: `3..44`) | 288E / 8 | `uint16` | 1–2 GPU or 4–8 GPU `node_lora` |
| `inkling2` | `INKLING2_SMALL_LAYOUT` | 48L (40L NVFP4 + 8L MXFP8) | 384E / 8 | `uint16` | 1–2 GPU or 4–8 GPU `node_lora` |

Key shared primitives:
- **LoRA Target Presets (`LORA_TARGET_PRESETS`)**: `auto`, `qwen-qv`, `inkling-attn`, `inkling-qv`, `qwen35-attn-gdn`, `qwen35-all-linear`, `glm5-attn-kda` (plus `"inkling-attn7"` in `NODE_LORA_TARGET_PRESETS` inside `nlop.node_lora.inkling2_patches`).
- **FP8 & Image Controls**: `FP8_MODES = ("auto", "dequantize", "native")` (`build_fp8_quantization_config`); `IMAGE_RESOLUTION_MODES = ("native", "budget")` (`build_image_processor_kwargs`, default native edges `65536`–`16777216`, budget shortest edge `3136`).
- **Thinking-Trace Parsing**: `parse_xml_think_trace` and `parse_inkling_thinking_trace` return `ParsedThinkingTrace` with `final_text` as the primary domain-agnostic answer surface alongside optional `code` extraction (`extract_code_block`, `extract_python_code`), `thinking_text`, `ended_cleanly`, and `truncated_in_thinking`.
- **Verified vLLM Export**: `export_vllm_adapter` and `verify_vllm_adapter_export` remap HF PEFT adapters to vLLM format with zero vision keys, matching tensor counts, and payload SHA-256 verification (`remap_manifest.json`). Extension formats can register custom verifiers via `register_vllm_export_verifier`.

---

## 4. Data Integrity & Telemetry (`nlop.data` & `nlop.telemetry`)

### Dataset Loading & Strict Split / Masking Rules (`nlop.data`)

- **`load_rows`**: Accepts only `train` and `eval` (normalizing `val`/`validation` -> `eval`), explicitly rejecting `test` or `heldout` splits. Enforces non-escaping relative image paths (`resolve_relative_image`) and hashes train vs. eval examples to prevent split leakage.
- **`load_train_curriculum`**: Strictly loads `train` examples for RL training (`select_step_rows` cycles deterministically per step).
- **`assistant_token_labels` & `supervision_weights`**: `assistant_token_labels` masks all prompt and image tokens with `-100` so SFT/RFT loss supervises strictly completion tokens; `supervision_weights` computes normalized microbatch token-mean weights and requires positive integer `supervised_tokens > 0` (raising `ValueError` on `0`). Zero-weight dummy padding (`local_sup_tokens == 0 -> 0.0`) for multi-rank FSDP2 rank balance is handled instead by `nlop.node_lora.fsdp_sft.compute_dp_token_loss_weight` (paired with `plan_dp_waves`).
- **`prepare_output_directory`**: Refuses to overwrite non-empty output directories silently unless `--resume` is active.

### Atomic Writers & Optional Telemetry (`nlop.telemetry`)

- **`atomic_write_bytes` / `atomic_write_json` / `append_jsonl` / `rename_exclusive`**: `atomic_write_bytes` and `atomic_write_json` write to a staged sibling temp file and overwrite via `Path.replace` (`fsync=False` default; calls `os.fsync` and `fsync_path` when `fsync=True`). `append_jsonl` opens the target directly in `"a"` append mode, writes finite JSON lines, and flushes (with optional `fsync=True`). `rename_exclusive` and `fsync_path` provide non-overwriting atomic directory publication for step-boundary checkpoints.
- **`OptionalWandbLogger.create`**: Takes a required keyword-only `project: str | None` parameter (alongside required keyword-only `name` and `config`, while defaulting `entity=None`, `mode=None`, `dir=None`, and `save_code=False`; disabled when `project` is `None` or empty, and trainer CLI `--wandb-project` defaults to `None`), forces `WANDB_DISABLE_CODE=true` and `WANDB_DISABLE_GIT=true`, and catches logging errors non-fatally so telemetry outages never abort training. When enabling W&B in your shell, supply your key via environment variable (e.g., `export WANDB_API_KEY=<your_key>`).
