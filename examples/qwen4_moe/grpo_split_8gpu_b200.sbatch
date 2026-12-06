#!/usr/bin/env bash
#SBATCH --job-name=nlop-qwen4-grpo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --time=08:00:00
#SBATCH --signal=B:TERM@180
#SBATCH --output=nlop-qwen4-grpo-%j.out

set -euo pipefail

: "${WEIGHTS_DIR:?Set WEIGHTS_DIR to local Qwen4-35B-A3B weights directory}"
: "${DATA_DIR:?Set DATA_DIR to RL prompt dataset directory}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to output directory}"

VLLM_TP_SIZE="${VLLM_TP_SIZE:-2}"
FSDP_GPUS="${FSDP_GPUS:-6}"
VLLM_GPUS="${VLLM_GPUS:-0,1}"
TRAIN_GPUS="${TRAIN_GPUS:-2,3,4,5,6,7}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_URL="http://127.0.0.1:${VLLM_PORT}"
MASTER_PORT="${MASTER_PORT:-29520}"

STEPS="${STEPS:-60}"
BATCH_TASKS="${BATCH_TASKS:-3}"
GROUP_SIZE="${GROUP_SIZE:-4}"
MAX_TOKENS="${MAX_TOKENS:-8192}"
MAX_LENGTH="${MAX_LENGTH:-32768}"
MAX_TURNS="${MAX_TURNS:-1}"
LR="${LR:-8e-6}"
KL_COEF="${KL_COEF:-0.02}"
LORA_RANK="${LORA_RANK:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_TARGETS="${LORA_TARGETS:-auto}"
REASONING_EFFORT="${REASONING_EFFORT:-low}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"
PLE_CPU_OFFLOAD="${PLE_CPU_OFFLOAD:-1}"
ALLOW_VISION_LORA="${ALLOW_VISION_LORA:-0}"
VISION_LORA_SCOPE="${VISION_LORA_SCOPE:-merger}"
REWARD_BACKEND="${REWARD_BACKEND:-http}"
REWARD_URL="${REWARD_URL:-http://127.0.0.1:8787}"
TOOL_SERVER_URL="${TOOL_SERVER_URL:-}"
SAVE_EVERY="${SAVE_EVERY:-10}"
SEED="${SEED:-42}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True

if [[ -n "${HF_OVERLAY:-}" ]]; then
  export PYTHONPATH="${HF_OVERLAY}:${PYTHONPATH:-}"
fi

mkdir -p "${OUTPUT_DIR}"

VLLM_PID=""
TRAIN_PID=""

cleanup() {
  if [[ -n "${TRAIN_PID}" ]] && kill -0 "${TRAIN_PID}" 2>/dev/null; then
    kill -TERM "${TRAIN_PID}" 2>/dev/null || true
    wait "${TRAIN_PID}" 2>/dev/null || true
  fi
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    kill -TERM "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT TERM INT

# 1. Launch vLLM rollout server on GPUs VLLM_GPUS (NEVER pass --reasoning-parser or HF_OVERLAY to vLLM!)
VLLM_CMD=(
  vllm serve "${WEIGHTS_DIR}"
  --served-model-name qwen4-moe
  --host 127.0.0.1
  --port "${VLLM_PORT}"
  --tensor-parallel-size "${VLLM_TP_SIZE}"
  --max-model-len "${MAX_LENGTH}"
  --max-num-seqs "${VLLM_MAX_NUM_SEQS:-64}"
  --kv-cache-dtype "${KV_CACHE_DTYPE}"
  --gpu-memory-utilization "${VLLM_GPU_MEM_UTIL:-0.85}"
  --trust-remote-code
  --enable-auto-tool-choice
  --tool-call-parser qwen4
  --enable-return-routed-experts
  --enable-lora
  --max-loras 2
  --max-lora-rank "${LORA_RANK}"
  --lora-dtype bfloat16
  --engram-config '{"cpu_offload":true}'
)

if [[ -n "${VLLM_CONTAINER_IMAGE:-}" ]]; then
  CUDA_VISIBLE_DEVICES="${VLLM_GPUS}" apptainer exec --nv "${VLLM_CONTAINER_IMAGE}" "${VLLM_CMD[@]}" \
    >"${OUTPUT_DIR}/vllm-server.log" 2>&1 &
else
  CUDA_VISIBLE_DEVICES="${VLLM_GPUS}" "${VLLM_CMD[@]}" \
    >"${OUTPUT_DIR}/vllm-server.log" 2>&1 &
fi
VLLM_PID=$!

# 2. Launch FSDP2 PEFT learner on GPUs TRAIN_GPUS
TRAIN_EXTRA=()
if [[ "${PLE_CPU_OFFLOAD}" == "1" ]]; then
  TRAIN_EXTRA+=(--ple-cpu-offload)
fi
if [[ "${ALLOW_VISION_LORA}" == "1" ]]; then
  TRAIN_EXTRA+=(--allow-vision-lora --vision-lora-scope "${VISION_LORA_SCOPE}")
fi
if [[ "${MAX_TURNS}" -gt 1 ]]; then
  TRAIN_EXTRA+=(--max-turns "${MAX_TURNS}")
  if [[ -n "${TOOL_SERVER_URL}" ]]; then
    TRAIN_EXTRA+=(--tool-server-url "${TOOL_SERVER_URL}")
  fi
fi
if [[ -n "${INIT_ADAPTER:-}" ]]; then
  TRAIN_EXTRA+=(--init-adapter "${INIT_ADAPTER}")
fi
if [[ -n "${WANDB_PROJECT:-}" ]]; then
  TRAIN_EXTRA+=(--wandb-project "${WANDB_PROJECT}")
fi

TRAIN_CMD=(
  torchrun
  --standalone
  --nproc_per_node="${FSDP_GPUS}"
  --master_port="${MASTER_PORT}"
  -m nlop.node_lora.fsdp_grpo
  --model "${WEIGHTS_DIR}"
  --model-family qwen4_moe
  --trust-remote-code
  --data-dir "${DATA_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --vllm-url "${VLLM_URL}"
  --vllm-base-model qwen4-moe
  --reward-backend "${REWARD_BACKEND}"
  --reward-url "${REWARD_URL}"
  --steps "${STEPS}"
  --batch-tasks "${BATCH_TASKS}"
  --group-size "${GROUP_SIZE}"
  --max-tokens "${MAX_TOKENS}"
  --max-length "${MAX_LENGTH}"
  --lr "${LR}"
  --kl-coef "${KL_COEF}"
  --lora-rank "${LORA_RANK}"
  --lora-alpha "${LORA_ALPHA}"
  --lora-targets "${LORA_TARGETS}"
  --reasoning-effort "${REASONING_EFFORT}"
  --save-every "${SAVE_EVERY}"
  --seed "${SEED}"
  "${TRAIN_EXTRA[@]}"
)

if [[ -n "${TRAIN_CONTAINER_IMAGE:-}" ]]; then
  CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}" apptainer exec --nv "${TRAIN_CONTAINER_IMAGE}" "${TRAIN_CMD[@]}" &
else
  CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}" "${TRAIN_CMD[@]}" &
fi
TRAIN_PID=$!
wait "${TRAIN_PID}"
