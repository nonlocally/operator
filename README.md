# nonlocally/operator (`nlop`)

`nlop` (`nonlocally-operator` v0.1.0, MIT License) is a domain- and paper-agnostic open-source ML systems library for single-node frontier Mixture-of-Experts (MoE) post-training (SFT/RFT) and exact-parity Online RL (Dr. GRPO) across any verifiable domain—including text, math, code, multimodal reasoning, science, and robotics.

---

## Core Design Principles

1. **Zero Core Dependencies & Non-Shadowing Import Boundary**:
   - Distribution name `nonlocally-operator` (`requires-python >=3.11`) declares `dependencies = []`.
   - Top-level `import nlop` uses PEP-562 lazy exports (`src/nlop/__init__.py`) and pure-stdlib core modules—never pulling `torch`, `transformers`, `peft`, `safetensors`, `numpy`, `PIL`, `wandb`, or `vllm` at import time or during CLI `--help` / `nlop-workflows` inspection.
   - Package name `nlop` is strictly disjoint from Python's stdlib `import operator`.
2. **Exact-Parity Cross-Engine MoE RL**:
   - `CheckpointSafeR3` supports unified `sigmoid` and `softmax` top-$k$ router replay, `>256` experts (`uint16` routed-expert codecs), and a LIFO backward stack for `use_reentrant=False` gradient checkpointing.
   - Dr. GRPO (`r - group_mean`, fixed `B * G` denominator, `T = 1.0` Schulman K3 reference KL) pairs with Truncated Importance Sampling (`tis_clipped_pg`) and a fail-closed cross-engine K3 KL parity gate that refuses to train on drifted inference-vs-learner logprobs.
3. **Single-Node 8-GPU FSDP2 + Packed-Expert Stack**:
   - Granular FSDP2 (`fully_shard(layer.mlp)` before `fully_shard(layer)`), shard-grouped streaming FP8→BF16 loading, pinned CPU local-shard `RefAdapterSwapper`, and atomic SHA-256 FSDP2 step-boundary checkpoints (`--resume`).
   - On-the-fly chunked NVFP4/MXFP8 expert dequantization into native `torch._grouped_mm` with deterministic `(T, top_k, H)` FP32 slot-scatter, Q-tiled Attention + RelBias, chunked large-vocabulary `lm_head` CE/logprobs, and memory-efficient KDA (`solve_triangular`).
4. **Fail-Closed `RewardServer` SDK (`nlop-reward-v1`)**:
   - `RewardServer` (`src/nlop/rewards/server.py`, a concise ~107-line facade inside the 1022-line rewards server/spool module) enforces `abort_never_zero`: per-batch positive/negative `ControlProbe` self-checks, strict JSON (`allow_nan=False`), SHA-256 `evaluator_identity` pinning, loopback-first + Bearer auth, and HTTP `503` on measurement or sandbox infrastructure faults rather than silent `0.0` rewards.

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

Inspect workflow contracts without a GPU or ML dependencies:

```bash
nlop-workflows --list
nlop-workflows --workflow node_online_grpo --json
```

Run both zero-friction CPU `RewardServer` example self-tests:

```bash
python examples/math_verifiable/reward_server.py --self-test
python examples/code_sandbox/reward_server.py --self-test
```

Serve a custom scorer with `nlop.RewardServer` (minimal ~10-line integration):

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

---

## Verified Live B200 Systems Telemetry

The table below reports pure systems telemetry (model dimensions, GPU topology, peak VRAM, throughput, cross-engine `KL_k3`, MoE router flips prevented, reload parity, and fault counts) recorded on live single-node NVIDIA B200 runs prior to open-source extraction:

| Model (Architecture / Quantization) | Workflow & Topology | Peak VRAM | Cross-Engine `KL_k3` & Parity | MoE Router Replay (R3) & Swap / Reload | Faults & Horizon Notes |
|---|---|---:|---|---|---|
| `Qwen3.5` (`0.8B–9B`) & `Qwen3.8-27B` (BF16 dense GDN+FA) | `2×B200` 80-step Online Dr. GRPO | `82.7 GiB` (`27B`) | `KL_k3 = 0.00043–0.00055` | `0.0` reload parity (dense model; R3 off) | `0` faults; 80/80 steps |
| `Qwen3.6-35B-A3B-FP8` (40L, 256E/8, `uint8`) | `2×B200` 80-step Online Dr. GRPO | `90.6 GiB` | `KL_k3 = 0.00235` | `33.1%` live (`59.0%` probe) `softmax` R3 router flips prevented | `0` faults; 80/80 steps |
| `Inkling-2-Mini` (`26B` Looped MoE, 24L, core 6..18 × 3 = 48 visits, 128E/8, `uint8`) | `2×B200` 80-step Online Dr. GRPO | — | `KL_k3 = 0.00461` | `33.1%` (`160.1M` slots) `sigmoid` R3 router flips prevented | `0` faults; 80/80 steps |
| `GLM-5.3-Flash` (`314B/18B`, 3 dense + 42 MoE, 288E/8, `uint16`) | `1×8×B200` 50-step `FSDP8` RFT + 60-step `TP2+FSDP6` Online Dr. GRPO | `134.0 GiB` (`FSDP8` RFT); `159.0 GiB` (`TP2+FSDP6` GRPO) | `mean KL_k3 = 0.00321`, `max 0.00373`; `0.0` reload MAE (`57.1M` LoRA params) | `54.82%` (`113,264,194 / 206,627,064`) flips prevented across 42 `uint16` routers; `RefAdapterSwapper` `38.1 MiB/rank` / `~7.5ms` | `0` faults; `178/178` controls passed; 50/50 RFT + 60/60 GRPO |
| `Inkling-2-Small` (`595B/17B`, 48L: 40L NVFP4 + 8L MXFP8, 384E/8, `uint16`) | `4×B200` `FSDP4` 60-step packed Thinking-RFT (`L=12,203`) | `148.1 GiB` alloc (`<22 GiB` host RAM delta, `14.4s` load) | `915–924 tok/s` via native `torch._grouped_mm` | `0.0` bit-exact reload parity via deterministic `(T, top_k, H)` FP32 slot-scatter | `0` faults; 60/60 Thinking-RFT |
| `Inkling-2-Small` (`595B/17B`, 48L: 40L NVFP4 + 8L MXFP8, 384E/8, `uint16`) | `1×8×B200` `TP4+FSDP4` Online Dr. GRPO (in-progress snapshot) | `max_peak_gib = 148.4 GiB` | `max_k3 = 0.00240`; `tis_clip <= 0.014%` | `27–33%` 48-router `uint16` R3 flips prevented; `38.3ms` LoRA hot-reload | `0` faults; **recorded at step `44/60` at fork time** |

> **Horizon Caveat**: The `Inkling-2-Small` `1×8×B200` `TP4+FSDP4` Online Dr. GRPO run was **recorded at step `44/60` at fork time** (an in-progress run checkpoint rather than a completed full-horizon run).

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
