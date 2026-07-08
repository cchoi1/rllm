#!/bin/bash
#SBATCH --partition=batch
#SBATCH --account=marlowe-m000123-pm04
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --mem=128GB
#SBATCH --cpus-per-task=32
#SBATCH --job-name="eval_bcb_fixer_qwen7b_qwen7b"
#SBATCH --output=eval_bcb_fixer_qwen7b_qwen7b.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=cchoi1@stanford.edu

set -euo pipefail

# --- Modules / compilers: ensure Triton builds with gcc/g++
module load slurm
# If nvhpc is loaded by default on this cluster, explicitly unload it.
module unload nvhpc 2>/dev/null || true
module load cudnn/cuda12/9.3.0.75
export CC=gcc
export CXX=g++

# --- Conda / env
source /scratch/m000123/miniconda3/etc/profile.d/conda.sh
conda activate /scratch/m000123/envs/rllm2

set -a
source ~/rllm/.env
set +a

# --- vLLM / torch env
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"
export VLLM_USE_V1=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_ENGINE_ITERATION_TIMEOUT_S=1000000000
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HYDRA_FULL_ERROR=1
export RAY_DISABLE_DASHBOARD=1

# (Optional but often helpful on shared clusters)
ray stop -f 2>/dev/null || true
pkill -9 -f "ray::" 2>/dev/null || true
rm -rf "/tmp/$USER"/ray_* 2>/dev/null || true

RLLM_DIR=$(python3 -c "import rllm, os; print(os.path.dirname(os.path.dirname(rllm.__file__)))")
cd "$RLLM_DIR"

# Single-script runner that:
#   1) launches base vLLM server (background)
#   2) waits until base is ready
#   3) launches fixer vLLM server (background)
#   4) waits until fixer is ready
#   5) runs examples/bugs/eval_bigcodebench_bugfixer.py
#   6) cleans up both servers on exit
#
# You can configure everything via environment variables (defaults below).

# ----------------------
# Base vLLM config
# ----------------------
BASE_MODEL_PATH="Qwen/Qwen2.5-Coder-7B-Instruct"
BASE_SERVED_MODEL_NAME="Qwen/Qwen2.5-Coder-7B-Instruct"
BASE_HOST="${BASE_HOST:-127.0.0.1}"
BASE_PORT="${BASE_PORT:-30000}"
BASE_TP="${BASE_TP:-1}"
BASE_CUDA_VISIBLE_DEVICES="0"

# ----------------------
# Fix vLLM config
# ----------------------
# FIX_MODEL_PATH="$HOME/rllm/checkpoints/rllm-agent/deepcoder-solver-oracle-qwen2.5-coder-7b-gpt-oss-20/merged_step_30"
FIX_MODEL_PATH="Qwen/Qwen2.5-Coder-7B-Instruct"
FIX_SERVED_MODEL_NAME="Qwen/Qwen2.5-Coder-7B-Instruct"
FIX_HOST="${FIX_HOST:-127.0.0.1}"
FIX_PORT="${FIX_PORT:-30001}"
FIX_TP="${FIX_TP:-1}"
FIX_CUDA_VISIBLE_DEVICES="1"

# ----------------------
# Eval config
# ----------------------
HF_DATASET="${HF_DATASET:-cchoi1/bigcodebench}"
HF_SPLIT="${HF_SPLIT:-v0.1.0_hf}"
START="${START:-0}"
MAX_EXAMPLES="${MAX_EXAMPLES:-1100}"
OUTPUT_JSONL="${OUTPUT_JSONL:-}"

BASE_TEMPERATURE="${BASE_TEMPERATURE:-0.2}"
BASE_TOP_P="${BASE_TOP_P:-0.95}"
BASE_MAX_TOKENS="${BASE_MAX_TOKENS:-2048}"

FIX_TEMPERATURE="${FIX_TEMPERATURE:-0.6}"
FIX_TOP_P="${FIX_TOP_P:-0.95}"
FIX_MAX_TOKENS="${FIX_MAX_TOKENS:-2048}"

# ----------------------
# Logging
# ----------------------
LOG_DIR="${LOG_DIR:-$RLLM_DIR/runs/eval_bcb_bugfixer}"
mkdir -p "$LOG_DIR"
BASE_LOG="${BASE_LOG:-$LOG_DIR/base_vllm_${BASE_PORT}.log}"
FIX_LOG="${FIX_LOG:-$LOG_DIR/fix_vllm_${FIX_PORT}.log}"
EVAL_LOG="${EVAL_LOG:-$LOG_DIR/eval.log}"

# ----------------------
# vLLM / torch env
# ----------------------
unset ROCR_VISIBLE_DEVICES ROCM_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
export VLLM_ALLOW_LONG_MAX_MODEL_LEN="${VLLM_ALLOW_LONG_MAX_MODEL_LEN:-1}"
export VLLM_ENGINE_ITERATION_TIMEOUT_S="${VLLM_ENGINE_ITERATION_TIMEOUT_S:-1000000000}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"

BASE_OPENAI_URL="http://${BASE_HOST}:${BASE_PORT}/v1"
FIX_OPENAI_URL="http://${FIX_HOST}:${FIX_PORT}/v1"

wait_for_server() {
  local url="$1"
  local name="$2"
  local pid="$3"
  local log="$4"
  local timeout_s="${5:-1800}"   # bump default to 30 min for first-time compile
  local start_ts
  start_ts="$(date +%s)"
  echo "[wait] Waiting for $name at ${url}/models (timeout=${timeout_s}s)"

  while true; do
    # If process died, surface the real error
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "[wait] ERROR: $name process (pid=$pid) exited before becoming ready." >&2
      echo "[wait] Last 200 lines of $log:" >&2
      tail -n 200 "$log" >&2 || true
      return 1
    fi

    if curl -fsS "${url}/models" >/dev/null 2>&1; then
      echo "[wait] $name is up."
      return 0
    fi

    local now_ts
    now_ts="$(date +%s)"
    if (( now_ts - start_ts > timeout_s )); then
      echo "[wait] ERROR: timed out waiting for $name at ${url}/models" >&2
      echo "[wait] Last 200 lines of $log:" >&2
      tail -n 200 "$log" >&2 || true
      return 1
    fi

    sleep 2
  done
}

cleanup() {
  set +e
  echo "[cleanup] stopping servers..."
  if [[ -n "${FIX_PID:-}" ]]; then kill "$FIX_PID" 2>/dev/null || true; fi
  if [[ -n "${BASE_PID:-}" ]]; then kill "$BASE_PID" 2>/dev/null || true; fi
  sleep 2
  if [[ -n "${FIX_PID:-}" ]]; then kill -9 "$FIX_PID" 2>/dev/null || true; fi
  if [[ -n "${BASE_PID:-}" ]]; then kill -9 "$BASE_PID" 2>/dev/null || true; fi
}
trap cleanup EXIT INT TERM

echo "[run] starting base vLLM..."
(
  echo "[base] MODEL_PATH=$BASE_MODEL_PATH"
  echo "[base] SERVED_MODEL_NAME=$BASE_SERVED_MODEL_NAME"
  echo "[base] CUDA_VISIBLE_DEVICES=$BASE_CUDA_VISIBLE_DEVICES TP=$BASE_TP HOST=$BASE_HOST PORT=$BASE_PORT"
  CUDA_VISIBLE_DEVICES="$BASE_CUDA_VISIBLE_DEVICES" \
    vllm serve "$BASE_MODEL_PATH" \
      --host "$BASE_HOST" \
      --port "$BASE_PORT" \
      --served-model-name "$BASE_SERVED_MODEL_NAME" \
      --tensor-parallel-size "$BASE_TP"
) >"$BASE_LOG" 2>&1 &
BASE_PID=$!
echo "[run] base pid=$BASE_PID log=$BASE_LOG"
wait_for_server "$BASE_OPENAI_URL" "base" "$BASE_PID" "$BASE_LOG" 900

echo "[run] starting fix vLLM..."
(
  echo "[fix] MODEL_PATH=$FIX_MODEL_PATH"
  echo "[fix] SERVED_MODEL_NAME=$FIX_SERVED_MODEL_NAME"
  echo "[fix] CUDA_VISIBLE_DEVICES=$FIX_CUDA_VISIBLE_DEVICES TP=$FIX_TP HOST=$FIX_HOST PORT=$FIX_PORT"
  CUDA_VISIBLE_DEVICES="$FIX_CUDA_VISIBLE_DEVICES" \
    vllm serve "$FIX_MODEL_PATH" \
      --host "$FIX_HOST" \
      --port "$FIX_PORT" \
      --served-model-name "$FIX_SERVED_MODEL_NAME" \
      --tensor-parallel-size "$FIX_TP"
) >"$FIX_LOG" 2>&1 &
FIX_PID=$!
echo "[run] fix pid=$FIX_PID log=$FIX_LOG"
wait_for_server "$FIX_OPENAI_URL" "fix" "$FIX_PID" "$FIX_LOG" 1800

echo "[run] running eval..."
set -x
EVAL_CMD=(python "examples/bugs/eval_bigcodebench_bugfixer.py"
  --hf_dataset "$HF_DATASET"
  --hf_split "$HF_SPLIT"
  --start "$START"
  --max_examples "$MAX_EXAMPLES"
  --base_model "$BASE_SERVED_MODEL_NAME"
  --base_model_url "$BASE_OPENAI_URL"
  --base_temperature "$BASE_TEMPERATURE"
  --base_top_p "$BASE_TOP_P"
  --base_max_tokens "$BASE_MAX_TOKENS"
  --fix_model "$FIX_SERVED_MODEL_NAME"
  --fix_model_url "$FIX_OPENAI_URL"
  --fix_temperature "$FIX_TEMPERATURE"
  --fix_top_p "$FIX_TOP_P"
  --fix_max_tokens "$FIX_MAX_TOKENS"
)
if [[ -n "$OUTPUT_JSONL" ]]; then
  EVAL_CMD+=(--output_jsonl "$OUTPUT_JSONL")
fi
"${EVAL_CMD[@]}" 2>&1 | tee "$EVAL_LOG"
set +x

echo "[run] done"
echo "  base log: $BASE_LOG"
echo "  fix  log: $FIX_LOG"
echo "  eval log: $EVAL_LOG"
