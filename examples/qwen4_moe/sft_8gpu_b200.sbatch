#!/usr/bin/env bash
#SBATCH --job-name=nlop-qwen4-sft
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --time=06:00:00
#SBATCH --output=nlop-qwen4-sft-%j.out

set -euo pipefail

: "${WEIGHTS_DIR:?Set WEIGHTS_DIR to local Qwen4-35B-A3B weights directory}"
: "${DATA_DIR:?Set DATA_DIR to dataset directory containing *.jsonl splits}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to output directory}"

NPROC="${NPROC:-8}"
STEPS="${STEPS:-100}"
BATCH_SIZE="${BATCH_SIZE:-8}"
MAX_LENGTH="${MAX_LENGTH:-32768}"
LR="${LR:-1e-4}"
LORA_RANK="${LORA_RANK:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_TARGETS="${LORA_TARGETS:-auto}"
REASONING_EFFORT="${REASONING_EFFORT:-low}"
PLE_CPU_OFFLOAD="${PLE_CPU_OFFLOAD:-1}"
ALLOW_VISION_LORA="${ALLOW_VISION_LORA:-0}"
VISION_LORA_SCOPE="${VISION_LORA_SCOPE:-merger}"
SAVE_EVERY="${SAVE_EVERY:-25}"
SEED="${SEED:-42}"
MASTER_PORT="${MASTER_PORT:-29510}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [[ -n "${HF_OVERLAY:-}" ]]; then
  export PYTHONPATH="${HF_OVERLAY}:${PYTHONPATH:-}"
fi

EXTRA_ARGS=()
if [[ "${PLE_CPU_OFFLOAD}" == "1" ]]; then
  EXTRA_ARGS+=(--ple-cpu-offload)
fi
if [[ "${ALLOW_VISION_LORA}" == "1" ]]; then
  EXTRA_ARGS+=(--allow-vision-lora --vision-lora-scope "${VISION_LORA_SCOPE}")
fi
if [[ "${RAW_COMPLETION:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--raw-completion)
fi
if [[ -n "${WANDB_PROJECT:-}" ]]; then
  EXTRA_ARGS+=(--wandb-project "${WANDB_PROJECT}")
fi

CMD=(
  torchrun
  --standalone
  --nproc_per_node="${NPROC}"
  --master_port="${MASTER_PORT}"
  -m nlop.node_lora.fsdp_sft
  --model "${WEIGHTS_DIR}"
  --model-family qwen4_moe
  --trust-remote-code
  --data-dir "${DATA_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --steps "${STEPS}"
  --batch-size "${BATCH_SIZE}"
  --max-length "${MAX_LENGTH}"
  --lr "${LR}"
  --lora-rank "${LORA_RANK}"
  --lora-alpha "${LORA_ALPHA}"
  --lora-targets "${LORA_TARGETS}"
  --reasoning-effort "${REASONING_EFFORT}"
  --save-every "${SAVE_EVERY}"
  --seed "${SEED}"
  "${EXTRA_ARGS[@]}"
)

if [[ -n "${CONTAINER_IMAGE:-}" ]]; then
  exec apptainer exec --nv "${CONTAINER_IMAGE}" "${CMD[@]}"
else
  exec "${CMD[@]}"
fi
