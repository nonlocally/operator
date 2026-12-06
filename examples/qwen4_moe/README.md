# Qwen4-35B-A3B (`qwen4_moe`) Single-Node FSDP2 SFT & Split-Node Online Dr. GRPO Templates

Cluster-agnostic Slurm templates for training `Qwen4-35B-A3B` (`model_type: "qwen4_moe"`) with `nlop`:

- [`sft_8gpu_b200.sbatch`](./sft_8gpu_b200.sbatch): 8-GPU single-node FSDP2 SFT / Thinking-RFT LoRA (`nlop.node_lora.fsdp_sft`).
- [`grpo_split_8gpu_b200.sbatch`](./grpo_split_8gpu_b200.sbatch): 8-GPU split-node Online Dr. GRPO (`TP2` vLLM rollout server + `FSDP6` PEFT learner via `nlop.node_lora.fsdp_grpo`), supporting single-turn and bounded multi-turn text/visual tool RL.
- [`preemptible_sft_resume.sbatch`](./preemptible_sft_resume.sbatch): Preemptible FSDP2 SFT/RFT launcher with `#SBATCH --signal=B:TERM@180` graceful drain and automatic `--resume` from `checkpoint-latest.json`.

## Key `qwen4_moe` Options

- **`--trust-remote-code`**: Automatically enabled when `--model-family qwen4_moe` (or auto-detected `qwen4_moe`) is active; override explicitly with `--no-trust-remote-code`.
- **`--ple-cpu-offload`**: Keeps the frozen 41 GB Per-Layer Embedding (PLE) N-gram table pinned in host CPU RAM instead of GPU VRAM, cutting resident BF16 base weights from ~112 GB to ~71 GB (matching vLLM's CPU-offloaded engram table).
- **`--lora-targets`**: Defaults (`auto`) to `qwen4-attn-gdn-indexer-shared` (`self_attn.{q,k,v,o}_proj`, `self_attn.indexer.index_qk_proj`, `linear_attn.{in_proj_qkv,in_proj_a,in_proj_b,in_proj_z,out_proj}`, and `mlp.shared_expert.{gate,up,down}_proj`). Additional presets: `qwen4-attn-gdn`, `qwen4-attn-gdn-shared`, `qwen4-attn-gdn-indexer`. Routed MoE experts stay frozen.
- **`--allow-vision-lora`** (opt-in, default off): Enables LoRA adapters on `model.visual.merger.{linear_fc1,linear_fc2}` (`--vision-lora-scope merger`, default) or merger + top vision blocks (`--vision-lora-scope merger+top_blocks`).
- **`--reasoning-effort`**: Native Qwen4 levels `xhigh`, `high`, `low`, `off`.
- **`--max-length`**: Configurable up to `131072` tokens across all trainers.

## Quick Start

```bash
export WEIGHTS_DIR=/path/to/Qwen4-35B-A3B
export DATA_DIR=/path/to/dataset
export OUTPUT_DIR=/path/to/runs/qwen4-sft-01

# 8-GPU FSDP2 SFT
sbatch -p "${SLURM_PARTITION:-gpu}" examples/qwen4_moe/sft_8gpu_b200.sbatch

# 8-GPU Split-Node Online Dr. GRPO (TP2 rollout + FSDP6 learner)
export OUTPUT_DIR=/path/to/runs/qwen4-grpo-01
export REWARD_URL=http://127.0.0.1:8787
export MAX_TURNS=4
sbatch -p "${SLURM_PARTITION:-gpu}" examples/qwen4_moe/grpo_split_8gpu_b200.sbatch

# Preemptible SFT with automatic SIGTERM checkpoint drain + resume
export OUTPUT_DIR=/path/to/runs/qwen4-preempt-01
sbatch -p "${SLURM_PARTITION:-gpu-preempt}" examples/qwen4_moe/preemptible_sft_resume.sbatch
```
