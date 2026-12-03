# nonlocally/operator (`nlop`)

**Single-node LoRA SFT and Online RL (GRPO) for large MoE models — from `0.8B` to `595B` on `1–8` GPUs.**

`nlop` (`nonlocally-operator` v0.1.0, MIT License) is a lightweight ML systems library for LoRA SFT/RFT and Online Dr. GRPO on dense and MoE models across verifiable domains (math, code, multimodal reasoning, science, robotics). It removes multi-node orchestration overhead, prevents silent MoE router-flip drift between vLLM rollouts and PyTorch training, and enforces fail-closed reward verification so infrastructure faults never become silent `0.0` rewards.

---

## Core Design Principles

1. **Zero Core Dependencies & Non-Shadowing Import Boundary**:
   - Distribution name `nonlocally-operator` (`requires-python >=3.11`) declares `dependencies = []`.
   - Top-level `import nlop` uses PEP-562 lazy exports (`src/nlop/__init__.py`) and pure-stdlib core modules—never pulling `torch`, `transformers`, `peft`, `safetensors`, `numpy`, `PIL`, `wandb`, or `vllm` at import time or during CLI `--help` / `nlop-workflows` inspection.
   - Package name `nlop` is strictly disjoint from Python's stdlib `import operator`.
2. **Router-Matched, Parity-Gated Online MoE RL**:
   - `CheckpointSafeR3` supports unified `sigmoid` and `softmax` top-$k$ router replay, `>256` experts (`uint16` routed-expert codecs), and a LIFO backward stack for `use_reentrant=False` gradient checkpointing.
   - Dr. GRPO (`r - group_mean`, fixed `B * G` denominator, `T = 1.0` Schulman K3 reference KL) pairs with Truncated Importance Sampling (`tis_clipped_pg`) and a fail-closed cross-engine K3 KL parity gate that refuses to train on drifted inference-vs-learner logprobs.
3. **Single-Node 8-GPU FSDP2 + Packed-Expert Stack**:
   - Granular FSDP2 (`fully_shard(layer.mlp)` before `fully_shard(layer)`), shard-grouped streaming FP8→BF16 loading, pinned CPU local-shard `RefAdapterSwapper`, and atomic SHA-256 FSDP2 step-boundary checkpoints (`--resume`).
   - On-the-fly chunked NVFP4/MXFP8 expert dequantization into native `torch._grouped_mm` with deterministic `(T, top_k, H)` FP32 slot-scatter, Q-tiled Attention + RelBias, chunked large-vocabulary `lm_head` CE/logprobs, and memory-efficient KDA (`solve_triangular`).
4. **Fail-Closed `RewardServer` SDK (`nlop-reward-v1`)**:
   - `RewardServer` (`src/nlop/rewards/server.py`) wraps any Python scorer callable with `POST /score`, per-batch positive/negative `ControlProbe` self-checks, strict JSON validation (`allow_nan=False`), SHA-256 `evaluator_identity` pinning, loopback-first + Bearer auth, and `abort_never_zero` (HTTP `503` on measurement or sandbox infrastructure faults rather than silent `0.0` rewards).

---

## Installation

Install core pure-stdlib `nlop` (control plane, workflow registry, and `RewardServer` SDK):

```bash
pip install -e .
```

Install with training, dev, and example extras via `uv` or `pip`:

```bash
uv sync --extra train --extra dev --extra examples
# or with pip:
pip install -e ".[train,examples]"
```

Verify isolated stdlib-only import and confirm `nlop` never shadows Python stdlib `operator`:

```bash
python -I -S -c "import sys, operator; sys.path.insert(0, 'src'); import nlop; assert nlop is not operator and operator.add(2, 3) == 5; print(nlop.__version__)"
```

> **Note on PyTorch / vLLM**: `[train]` installs `transformers`, `peft`, `accelerate`, `wandb`, `Pillow`, and `safetensors` (`>=3.11`). GPU training workflows expect a compatible CUDA PyTorch (`torch`) environment (with PyTorch 2.14+ FSDP2 support for `nlop.node_lora`) and `vllm` / `vllm-rs` for online rollout workflows.

---

## Architecture Overview

```text
                      ┌──────────────────────────────────────────┐
                      │         nlop.workflows (registry)        │
                      └────────────────────┬─────────────────────┘
                                           │
        ┌──────────────────────────────────┼──────────────────────────────────┐
        ▼                                  ▼                                  ▼
┌───────────────────┐            ┌───────────────────┐            ┌───────────────────┐
│   nlop.node_lora  │            │   nlop.rl_lora    │            │   nlop.sft_lora   │
│  (4-8 GPU FSDP2   │            │  (1-2 GPU Exact-  │            │  (1-GPU SFT/RFT)  │
│   + Packed MoE)   │            │   Parity MoE RL)  │            │                   │
│ - fsdp_loader     │            │ - r3 (Checkpoint  │            │ - train           │
│ - fsdp_sft        │───────────▶│   SafeR3)         │            └─────────┬─────────┘
│ - fsdp_grpo       │            │ - loss            │                      │
│ - vllm_rust_client│            │ - vllm_backend    │                      │
│ - glm5_patches    │            │ - vllm_worker     │                      │
│ - inkling2_patches│            │ - vllm_train      │                      │
└────────┬──────────┘            │ - train           │                      │
         │                       │ - checkpoint      │                      │
         │                       └─────────┬─────────┘                      │
         │                                 │                                │
         └─────────────────────────────────┼────────────────────────────────┘
                                           ▼
                       ┌───────────────────────────────────────┐
                       │   Shared Core (pure-stdlib import)    │
                       │ - nlop.model_families / nlop.inkling  │
                       │ - nlop.telemetry / nlop.data          │
                       └───────────────────┬───────────────────┘
                                           │
                                           ▼
                       ┌───────────────────────────────────────┐
                       │    nlop.rewards (RewardServer SDK)    │
                       │ - protocol (strict JSON, faults)      │
                       │ - server (POST /score, ControlProbes) │
                       │ - client (HTTP / Spool / InProcess)   │
                       └───────────────────┬───────────────────┘
                                           │ HTTP / Spool
                          ┌────────────────┴────────────────┐
                          ▼                                 ▼
              examples/math_verifiable/         examples/code_sandbox/
```

- **`NODE_LOADER_SPECS`** (`nlop.node_lora.fsdp_loader`) currently registers `glm5_next` (`GLM5_NEXT_NODE_LOADER`) and `inkling2` (`INKLING2_NODE_LOADER`); `qwen3_5`, `qwen3_5_moe`, and `inkling2_loop` use the 1–2 GPU `sft_lora` and `rl_lora` workflows.

---

## Registered Workflows & CLI Entrypoints

`pyproject.toml` installs 7 console scripts mapped to the 6 explicit contracts in `nlop.workflows.WORKFLOWS`:

| Workflow ID | Kind | Total GPUs | Console Script | Module / Default Launcher |
|---|---|---:|---|---|
| `sft_lora` | `sft` | 1 | `nlop-sft` | `python -m nlop.sft_lora.train` |
| `rl_lora` | `rl` | 1 | `nlop-rl` | `python -m nlop.rl_lora.train` |
| `online_grpo` | `rl` | 2 | `nlop-rl-vllm` | `python -m nlop.rl_lora.vllm_train` |
| `node_sft_rft` | `sft` | 8 | `nlop-node-sft` | `torchrun --standalone --nproc_per_node=8 -m nlop.node_lora.fsdp_sft` (also supports 4 GPUs) |
| `node_online_grpo` | `rl` | 8 | `nlop-node-grpo` | `torchrun --standalone --nproc_per_node=6 -m nlop.node_lora.fsdp_grpo` (TP2+FSDP6; use `--nproc_per_node=4` for TP4+FSDP4) |
| `reward_server` | `reward` | 0 | `nlop-reward-server` | `python -m nlop.rewards.server` |
| *(registry CLI)* | `—` | 0 | `nlop-workflows` | `python -m nlop.workflows` (`--list`, `--kind`, `--workflow`, `--json`) |

---

## Quickstart

### 1. Zero-GPU Verification (30 Seconds)

Inspect workflow contracts and run both built-in `RewardServer` self-tests without a GPU or ML dependencies:

```bash
nlop-workflows --list
nlop-workflows --workflow node_online_grpo --json

python examples/math_verifiable/reward_server.py --self-test
python examples/code_sandbox/reward_server.py --self-test
```

### 2. 5-Minute 1-GPU Quickstart (Public Model, `>=16 GB` VRAM)

Run a real 1-GPU LoRA SFT smoke run on `Qwen/Qwen2.5-0.5B-Instruct` using `nlop-sft`'s built-in synthetic arithmetic-to-code dataset (no external dataset download required), then run 1-GPU verifiable RL against `examples/math_verifiable`:

```bash
# Step 1 (1 GPU, ~1 min): 20-step LoRA SFT with automatic reload parity check
nlop-sft \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --run-name quickstart-sft \
  --output-dir runs/quickstart-sft \
  --steps 20 --lora-rank 16 --save-every 10

# Optional: add --wandb-entity <org> --wandb-project <proj> to stream metrics to W&B.
# To resume from a saved step checkpoint, pass --resume runs/quickstart-sft/checkpoints/step_000010
# (note: --resume and --init-adapter are mutually exclusive).

# Step 2 (Terminal 1, CPU): start the verifiable math RewardServer with control probes
python -m examples.math_verifiable.reward_server --host 127.0.0.1 --port 8788

# Step 3 (Terminal 2, 1 GPU): run 1-GPU verifiable policy-gradient RL against the RewardServer
nlop-rl \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --data-dir examples/math_verifiable \
  --run-name quickstart-math-rl \
  --output-dir runs/quickstart-math-rl \
  --reward-backend http --reward-url http://127.0.0.1:8788 \
  --steps 10 --group-size 4 --lora-rank 16
```

> **Practical Tips (`nlop-sft` / `nlop-rl-vllm` / `nlop-node-grpo`):**
> - **Data layout:** `--data-dir` loads all root-level `*.jsonl` files (`split: "train"` and `split: "eval"` required unless `--prompt-only`). Relative image paths must stay inside `--data-dir` (use copies or hardlinks rather than symlinks pointing outside `--data-dir`).
> - **LoRA rank & W&B:** `nlop-sft` accepts `--lora-rank` in `1..128` (`--lora-alpha` defaults to `2 * rank`). Install `[train]` for optional `wandb` logging.
> - **Disk hygiene on long online GRPO runs:** `nlop-rl-vllm` and `nlop-node-grpo` default to `--staging-keep-last 3`, automatically pruning superseded hot-reload adapter directories under `staging/` so multi-hundred-step RL runs stay bounded on disk.

### 3. Build a Custom `RewardServer` (~10 Lines)

```python
from nlop import ControlProbe, RewardCandidateResult, RewardServer


def score_fn(cand):
    ok = cand.completion.strip() == "42"
    return RewardCandidateResult(
        candidate_id=cand.candidate_id, reward=1.0 if ok else 0.0, passed=ok
    )


probes = [
    ControlProbe(name="pos", completion="42", expect_passed=True, exact_reward=1.0),
    ControlProbe(name="neg", completion="0", expect_passed=False, exact_reward=0.0),
]
with RewardServer(score_fn, controls=probes, host="127.0.0.1", port=8787) as srv:
    srv.serve()
```

### 4. Multi-GPU Single-Node Online Dr. GRPO (`TP4+FSDP4`, 8 GPUs)

```bash
# Terminal 1 (CPU): start verifiable math RewardServer with control probes
python -m examples.math_verifiable.reward_server --host 127.0.0.1 --port 8788

# Terminal 2 (GPUs 0..3): start vLLM / vllm-rs rollout server with routed-expert capture + LoRA hot-reload
# Terminal 3 (GPUs 4..7): launch FSDP4 Online Dr. GRPO learner
torchrun --standalone --nproc_per_node=4 -m nlop.node_lora.fsdp_grpo \
  --model /path/to/model --data-dir examples/math_verifiable \
  --curriculum-jsonl examples/math_verifiable/sample_tasks.jsonl \
  --output-dir runs/math-grpo --vllm-url http://127.0.0.1:8000 \
  --reward-backend http --reward-url http://127.0.0.1:8788 \
  --r3-mode replay --tis-mode clipped --parity-gate fail --on-control-fault abort \
  --staging-keep-last 3
```

---

## Verified Live B200 Systems Telemetry

The table below reports pure systems telemetry (model dimensions, GPU topology, peak VRAM, throughput, cross-engine `KL_k3`, MoE router flips prevented, reload parity, and fault counts) recorded on live single-node NVIDIA B200 runs:

| Model (Architecture / Quantization) | Workflow & Topology | Peak VRAM | Cross-Engine `KL_k3` & Parity | MoE Router Replay (R3) & Swap / Reload | Faults & Horizon Notes |
|---|---|---:|---|---|---|
| `Qwen3.5` (`0.8B–9B`) & `Qwen3.8-27B` (BF16 dense GDN+FA) | `2×B200` 80-step Online Dr. GRPO | `82.7 GiB` (`27B`) | `KL_k3 = 0.00043–0.00055` | `0.0` reload parity (dense model; R3 off) | `0` faults; 80/80 steps |
| `Qwen3.6-35B-A3B-FP8` (40L, 256E/8, `uint8`) | `2×B200` 80-step Online Dr. GRPO | `90.6 GiB` | `KL_k3 = 0.00235` | `33.1%` live (`59.0%` probe) `softmax` R3 router flips prevented | `0` faults; 80/80 steps |
| `Inkling-2-Mini` (`26B` Looped MoE, 24L, core 6..18 × 3 = 48 visits, 128E/8, `uint8`) | `2×B200` 80-step Online Dr. GRPO | — | `KL_k3 = 0.00461` | `33.1%` (`160.1M` slots) `sigmoid` R3 router flips prevented | `0` faults; 80/80 steps |
| `GLM-5.3-Flash` (`314B/18B`, 3 dense + 42 MoE, 288E/8, `uint16`) | `1×8×B200` 50-step `FSDP8` RFT + 60-step `TP2+FSDP6` Online Dr. GRPO | `134.0 GiB` (`FSDP8` RFT); `159.0 GiB` (`TP2+FSDP6` GRPO) | `mean KL_k3 = 0.00321`, `max 0.00373`; `0.0` reload MAE (`57.1M` LoRA params) | `54.82%` (`113,264,194 / 206,627,064`) flips prevented across 42 `uint16` routers; `RefAdapterSwapper` `38.1 MiB/rank` / `~7.5ms` | `0` faults; `178/178` controls passed; 50/50 RFT + 60/60 GRPO |
| `Inkling-2-Small` (`595B/17B`, 48L: 40L NVFP4 + 8L MXFP8, 384E/8, `uint16`) | `4×B200` `FSDP4` 60-step packed Thinking-RFT (`L=12,203`) | `148.1 GiB` alloc (`<22 GiB` host RAM delta, `14.4s` load) | `915–924 tok/s` via native `torch._grouped_mm` | `0.0` bit-exact reload parity via deterministic `(T, top_k, H)` FP32 slot-scatter | `0` faults; 60/60 Thinking-RFT |
| `Inkling-2-Small` (`595B/17B`, 48L: 40L NVFP4 + 8L MXFP8, 384E/8, `uint16`) | `1×8×B200` `TP4+FSDP4` 60-step Online Dr. GRPO (`2.55h`) | `148.43 GiB` max (`148.35 GiB` mean) | `mean KL_k3 = 0.00214`, `max 0.00244`; `tis_clip <= 0.037%` (mean `0.0067%`); `639.4 tok/s` mean vLLM | `29.81%` (`58,054,358 / 194,765,664`) flips prevented across 48 `uint16` routers (`26.55%–34.02%`/step); `38.3ms` LoRA hot-reload | `0` faults; 60/60 parity gates & optimizer steps |

### Live `nlop` Package Qualification (Single-Node NVIDIA B200)

End-to-end hardware qualification executed directly on the packaged `nlop` v0.1.0 release:

| Allocation | Surface Verified | Key Observed Receipts |
|---|---|---|
| `1×B200` | `RewardServer` (`math_verifiable` + `code_sandbox`), `nlop-sft`, `nlop-rl --init-adapter` → `--resume`, CUDA primitives, `vllm` (`sm_100`) | `0.0` SFT reload MAE; `503` `abort_never_zero` verified; `72/72` `384E uint16` `CheckpointSafeR3` flips prevented; `nvfp4`/`mxfp8` `torch._grouped_mm` + `TIS + K3` passed; live `vllm serve` + `VLLMRustClient.generate_batch` + `nlop.rl_lora.vllm_worker` passed |
| `2×B200` | Multi-GPU NCCL `FSDP2` (`nlop.node_lora`) | Granular `layer.mlp` + `layer` FSDP2 (`3` DP=2 steps); `RefAdapterSwapper` (`0.0`); FSDP2 reload parity (`0.0`); atomic checkpoint; `collective_fail_closed_barrier` clean pass & single-rank fault abort without deadlock |
| `1×8×B200` | `nlop-node-grpo` (`TP4+FSDP4`, `Inkling-2-Small` `595B`) + `examples/math_verifiable` `RewardServer` (`2` steps + `--sanity-probe` + exact `--resume`) | `19.2s` streaming load (`24` shards, `192` packed quantized tensors); `123.10 GiB` max peak; `KL_k3 = 0.00113–0.00115`; `845–848 tok/s` vLLM; `20.37%` (`129,811 / 637,248`) 48-router `uint16` R3 flips prevented; `tis_clip = 0.0%`; `2/2` optimizer steps (`grad_norm = 0.021–0.032`); live `/v1/load_lora_adapter` `--sanity-probe` & step-1 → step-2 `--resume` passed; `0` faults |

---

## Documentation

- [Architecture, Packaging, Model Families, & Workflows](docs/architecture.md)
- [Single-Node FSDP2, Packed-Expert Patches, & Split-Node GRPO](docs/node-fsdp2.md)
- [Exact-Parity MoE RL (`CheckpointSafeR3`, Dr. GRPO, TIS, & 1–2 GPU Trainers)](docs/rl-parity.md)
- [`RewardServer` SDK (`nlop-reward-v1`) & Isolation Examples](docs/rewards.md)
- [Example: Verifiable Math RewardServer (`examples/math_verifiable/`)](examples/math_verifiable/README.md)
- [Example: Isolated Code Sandbox RewardServer (`examples/code_sandbox/`)](examples/code_sandbox/README.md)

---

## License

Licensed under the [MIT License](LICENSE).
