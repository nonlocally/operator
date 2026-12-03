<div align="center">

<a href="https://nonlocally.com">
  <img src="docs/assets/nonlocally-logo.svg" alt="nonlocally" width="240" />
</a>

<h1>operator (<code>nlop</code>)</h1>

<p><strong>Single-node LoRA SFT and Online RL (GRPO) for large MoE models — from <code>0.8B</code> to <code>595B</code> on <code>1–8</code> GPUs.</strong></p>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-0000f3?style=flat-square" alt="License: MIT" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/version-v0.1.0-111827?style=flat-square" alt="Version: v0.1.0" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" /></a>
  <a href="#pick-your-workflow"><img src="https://img.shields.io/badge/GPUs-1--8%20Single%20Node-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="1-8 GPUs Single Node" /></a>
  <a href="#install"><img src="https://img.shields.io/badge/core%20deps-0%20(stdlib)-10B981?style=flat-square" alt="Core Deps: 0 (stdlib)" /></a>
</p>

<p>
  <a href="#install">Install</a> &bull;
  <a href="#quickstart">5-Min Quickstart</a> &bull;
  <a href="#2-wrap-your-own-verifier-in-10-lines">Custom Verifier</a> &bull;
  <a href="#pick-your-workflow">Workflows</a> &bull;
  <a href="#benchmarks--verified-hardware-runs-single-node-nvidia-b200">Benchmarks</a> &bull;
  <a href="#deep-dive-docs--examples">Docs</a>
</p>

</div>

`nlop` (`nonlocally-operator`, MIT License) lets you run LoRA SFT/RFT and vLLM-backed Online Dr. GRPO on a single machine—without Ray clusters, silent MoE router drift between rollout and training, or broken reward pipelines.

## Why `nlop`?

- **1–8 GPUs, single node:** Run small dense models on 1 GPU (`>=16 GB` VRAM) or scale up to `314B–595B` quantized MoEs on a single 8-GPU node with FSDP2 + LoRA.
- **Stable Online RL for MoEs:** Replays vLLM's exact MoE router choices (`CheckpointSafeR3`) inside PyTorch and checks train–inference logprob parity every step, stopping the 30%–55% expert flips that silently break MoE RL.
- **Bring any Python verifier:** Wrap math, code, or simulator checks in a ~10-line `RewardServer` with built-in control probes and `503` fail-closed error handling (infra crashes never become silent `0.0` rewards).
- **Minimal, hackable core:** Zero core dependencies (`dependencies = []`), pure-stdlib control plane (`import nlop` never pulls `torch` or shadows stdlib `operator`).

---

## Install

```bash
# Core SDK, workflow registry, and RewardServer (pure stdlib, zero ML deps)
pip install -e .

# Full training, dev, and example extras (expects CUDA PyTorch + vLLM for online RL)
uv sync --extra train --extra dev --extra examples
# or: pip install -e ".[train,examples]"
```

Verify installation (works without a GPU):

```bash
nlop-workflows --list
python examples/math_verifiable/reward_server.py --self-test
python examples/code_sandbox/reward_server.py --self-test
```

---

## Quickstart

### 1. Run 1-GPU LoRA SFT + Verifiable RL in 5 Minutes (`>=16 GB` VRAM)

Start with `Qwen/Qwen2.5-0.5B-Instruct` using `nlop-sft`'s built-in synthetic task (no dataset download required), then run 1-GPU verifiable RL against `examples/math_verifiable`:

```bash
# Step 1 (1 GPU, ~1 min): 20-step LoRA SFT with automatic reload parity verification
nlop-sft \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --run-name quickstart-sft \
  --output-dir runs/quickstart-sft \
  --steps 20 --lora-rank 16 --save-every 10

# Step 2 (Terminal 1, CPU): start the verifiable math RewardServer
python -m examples.math_verifiable.reward_server --host 127.0.0.1 --port 8788

# Step 3 (Terminal 2, 1 GPU): run 1-GPU verifiable RL against the RewardServer
nlop-rl \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --data-dir examples/math_verifiable \
  --run-name quickstart-math-rl \
  --output-dir runs/quickstart-math-rl \
  --reward-backend http --reward-url http://127.0.0.1:8788 \
  --steps 10 --group-size 4 --lora-rank 16
```

- **Track runs on W&B:** pass `--wandb-entity <org> --wandb-project <project>` (installed via `[train]`).
- **Resume a checkpoint:** pass `--resume runs/quickstart-sft/checkpoints/step_000010` (`--resume` and `--init-adapter` are mutually exclusive).
- **Custom dataset layout:** `--data-dir` reads all root-level `*.jsonl` files (`split: "train"` and `split: "eval"` required for SFT). Keep any relative image paths inside `--data-dir` (copy or hardlink instead of symlinking outside).

### 2. Wrap Your Own Verifier in ~10 Lines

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

### 3. Scale Up to 2–8 GPUs (Online Dr. GRPO + vLLM)

```bash
# Terminal 1 (CPU): start your RewardServer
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

## Pick Your Workflow

| GPUs | Command | What It Runs | Best For |
|---:|---|---|---|
| `0` | `nlop-reward-server` | Fail-closed HTTP / spool verifier server | Custom math, code, or simulator rewards |
| `1` | `nlop-sft` | LoRA SFT / RFT (`--lora-rank 1..128`, VLM + sequence packing) | Fast fine-tuning & thinking-trace RFT |
| `1` | `nlop-rl` | Synchronous on-policy grouped RL | Lightweight 1-GPU verifiable RL |
| `2` | `nlop-rl-vllm` | Split vLLM rollout + HF learner Online Dr. GRPO (`--staging-keep-last 3`) | `7B–35B` dense & MoE Online GRPO |
| `4–8` | `nlop-node-sft` | Granular FSDP2 + packed quantized MoE SFT/RFT | `300B–600B` single-node SFT/RFT |
| `8` | `nlop-node-grpo` | Split `TP2+FSDP6` or `TP4+FSDP4` Online Dr. GRPO | `300B–600B` single-node MoE RL |

**Built-in model families:** `Qwen3.5` / `Qwen3.6` / `Qwen3.8` (dense & MoE), `GLM-5.3-Flash` (`314B`), `Inkling-2-Mini` (`26B` looped MoE), `Inkling-2-Small` (`595B` NVFP4+MXFP8), plus standard Hugging Face causal LMs (`nlop-workflows --json` inspects every contract).

---

## Benchmarks & Verified Hardware Runs (Single-Node NVIDIA B200)

Pure systems telemetry recorded on live single-node B200 runs across dense and large MoE models:

| Model (Architecture / Quantization) | Workflow & Topology | Peak VRAM | Cross-Engine `KL_k3` & Parity | MoE Router Replay (R3) & Reload | Faults & Horizon |
|---|---|---:|---|---|---|
| `Qwen3.5` (`0.8B–9B`) & `Qwen3.8-27B` (BF16 dense) | `2×B200` 80-step Online Dr. GRPO | `82.7 GiB` (`27B`) | `KL_k3 = 0.00043–0.00055` | `0.0` reload parity (dense; R3 off) | `0` faults; 80/80 steps |
| `Qwen3.6-35B-A3B-FP8` (40L, 256E/8, `uint8`) | `2×B200` 80-step Online Dr. GRPO | `90.6 GiB` | `KL_k3 = 0.00235` | `33.1%` live (`59.0%` probe) `softmax` flips prevented | `0` faults; 80/80 steps |
| `Inkling-2-Mini` (`26B` Looped MoE, 48 visits, 128E/8) | `2×B200` 80-step Online Dr. GRPO | — | `KL_k3 = 0.00461` | `33.1%` (`160.1M` slots) `sigmoid` flips prevented | `0` faults; 80/80 steps |
| `GLM-5.3-Flash` (`314B/18B`, 42 MoE, 288E/8, `uint16`) | `1×8×B200` 50-step `FSDP8` RFT + 60-step `TP2+FSDP6` GRPO | `134.0 GiB` (RFT); `159.0 GiB` (GRPO) | `mean KL_k3 = 0.00321`, `max 0.00373`; `0.0` reload MAE | `54.82%` (`113.3M`) flips prevented; `~7.5ms` ref swap | `0` faults; `178/178` controls; 50+60 steps |
| `Inkling-2-Small` (`595B/17B`, NVFP4+MXFP8, 384E/8) | `4×B200` `FSDP4` 60-step packed RFT (`L=12,203`) | `148.1 GiB` (`14.4s` load) | `915–924 tok/s` (`torch._grouped_mm`) | `0.0` bit-exact reload parity | `0` faults; 60/60 RFT |
| `Inkling-2-Small` (`595B/17B`, NVFP4+MXFP8, 384E/8) | `1×8×B200` `TP4+FSDP4` 60-step Online Dr. GRPO (`2.55h`) | `148.43 GiB` max | `mean KL_k3 = 0.00214`, `max 0.00244`; `tis_clip <= 0.037%`; `639.4 tok/s` | `29.81%` (`58,054,358` slots) flips prevented; `38.3ms` hot-reload | `0` faults; 60/60 parity gates |

<details>
<summary>Packaged release qualification receipts (1×, 2×, and 8×B200)</summary>

| Allocation | Surface Verified | Observed Receipts |
|---|---|---|
| `1×B200` | `RewardServer` (`math_verifiable` + `code_sandbox`), `nlop-sft`, `nlop-rl --init-adapter` → `--resume`, CUDA kernels, `vllm` | `0.0` SFT reload MAE; `503` `abort_never_zero`; `72/72` `384E uint16` R3 flips prevented; live `vllm` + `nlop.rl_lora.vllm_worker` |
| `2×B200` | Multi-GPU NCCL `FSDP2` (`nlop.node_lora`) | Granular `layer.mlp` + `layer` FSDP2; `RefAdapterSwapper` (`0.0`); atomic checkpoint & fail-closed collective barrier |
| `1×8×B200` | `nlop-node-grpo` (`TP4+FSDP4`, `Inkling-2-Small` `595B`) + `examples/math_verifiable` (`2` steps + `--sanity-probe` + `--resume`) | `19.2s` streaming load; `123.10 GiB` peak; `KL_k3 = 0.00113–0.00115`; `845–848 tok/s`; `20.37%` (`129,811 / 637,248`) R3 flips prevented; `0` faults |

</details>

---

## Deep-Dive Docs & Examples

- [Architecture, Model Families, & Workflows](docs/architecture.md)
- [MoE Online RL (`CheckpointSafeR3`, Dr. GRPO, TIS, & 1–2 GPU Trainers)](docs/rl-parity.md)
- [Single-Node FSDP2, Packed Quantized Experts, & Split-Node GRPO](docs/node-fsdp2.md)
- [`RewardServer` SDK (`nlop-reward-v1`)](docs/rewards.md)
- [Example: Verifiable Math `RewardServer`](examples/math_verifiable/README.md)
- [Example: Isolated Code Sandbox `RewardServer`](examples/code_sandbox/README.md)

## License

Licensed under the [MIT License](LICENSE).
