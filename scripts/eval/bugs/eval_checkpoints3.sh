#!/bin/bash
#SBATCH --partition=batch
#SBATCH --account=marlowe-m000123-pm04
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --mem=128GB
#SBATCH --cpus-per-task=32
#SBATCH --job-name="eval_ckpts_large_embed_bcb_step50"
#SBATCH --output=eval_ckpts_large_embed_bcb_step50.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=cchoi1@stanford.edu

set -euo pipefail

# --- Modules / compilers: ensure Triton builds with gcc/g++
module load slurm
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

# -----------------------------
# Checkpoint root
# -----------------------------
# CHECKPOINT_ROOT="/scratch/m000123/context_manager_caroline/rllm/checkpoints/rllm-agent/bcb-generator-fixer-qwen2.5-coder-7b-marlowe-v3-large"
CHECKPOINT_ROOT="/scratch/m000123/context_manager_caroline/rllm/checkpoints/rllm-agent/large-embed-diff-qwen7b-target-bcb-generator-fixer-qwen2.5-coder-7b-marlowe"
STEPS=50

# Where merged HF checkpoints will be written
MERGED_ROOT="${MERGED_ROOT:-${CHECKPOINT_ROOT}/merged_hf}"

if [[ -z "$CHECKPOINT_ROOT" ]]; then
    echo "ERROR: CHECKPOINT_ROOT environment variable is required."
    exit 1
fi
if [[ ! -d "$CHECKPOINT_ROOT" ]]; then
    echo "ERROR: Checkpoint root directory does not exist: $CHECKPOINT_ROOT"
    exit 1
fi

# -----------------------------
# Configuration
# -----------------------------
HOST="0.0.0.0"
PORT=30005
TP=1
DP=2
CUDA_DEVICES=0,1
N_PARALLEL=64
FIXER_ATTEMPTS_VAL=1
VAL_DATASETS="${VAL_DATASETS:-bugbench:test_small bugbench_human:test_small bugbench_qwen7b_sampled:test_small bugbench_gpt-oss-20b_sampled:test_small}"
OUTPUT_DIR="${OUTPUT_DIR:-logs/eval/bugs/}"
MODEL_NAME="Qwen/Qwen2.5-Coder-7B-Instruct"

unset ROCR_VISIBLE_DEVICES ROCM_VISIBLE_DEVICES HIP_VISIBLE_DEVICES 2>/dev/null || true
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
export VLLM_ALLOW_LONG_MAX_MODEL_LEN="${VLLM_ALLOW_LONG_MAX_MODEL_LEN:-1}"
export VLLM_ENGINE_ITERATION_TIMEOUT_S="${VLLM_ENGINE_ITERATION_TIMEOUT_S:-1000000000}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"

BASE_URL="http://127.0.0.1:${PORT}/v1"

mkdir -p "$OUTPUT_DIR"
mkdir -p "$MERGED_ROOT"

# -----------------------------
# Find checkpoints to evaluate
# -----------------------------
CHECKPOINTS=()
if [[ -n "${STEPS:-}" ]]; then
    IFS=',' read -ra STEP_ARRAY <<< "$STEPS"
    for step in "${STEP_ARRAY[@]}"; do
        ckpt_path="${CHECKPOINT_ROOT}/global_step_${step}/actor"
        if [[ -d "$ckpt_path" ]]; then
            CHECKPOINTS+=("$ckpt_path")
        else
            echo "WARNING: Checkpoint not found: $ckpt_path"
        fi
    done
else
    while IFS= read -r -d '' dir; do
        CHECKPOINTS+=("$dir")
    done < <(find "$CHECKPOINT_ROOT" -maxdepth 1 -type d -name "global_step_*" -print0 | sort -z -V)
fi

if [[ ${#CHECKPOINTS[@]} -eq 0 ]]; then
    echo "ERROR: No checkpoints found in: $CHECKPOINT_ROOT"
    exit 1
fi

echo "=============================================="
echo "Checkpoint Evaluation Pipeline"
echo "=============================================="
echo "Checkpoint root: $CHECKPOINT_ROOT"
echo "Merged HF root:  $MERGED_ROOT"
echo "Found ${#CHECKPOINTS[@]} checkpoint(s):"
for ckpt in "${CHECKPOINTS[@]}"; do
    echo "  - $(basename "$ckpt")"
done
echo "=============================================="
echo ""

# -----------------------------
# Helper: Kill vLLM server
# -----------------------------
cleanup_vllm() {
    echo "[cleanup] Stopping vLLM server..."
    if [[ -n "${VLLM_PID:-}" ]]; then
        kill "$VLLM_PID" 2>/dev/null || true
        wait "$VLLM_PID" 2>/dev/null || true
    fi
    pkill -9 -f "vllm.*--port.*${PORT}" 2>/dev/null || true
    sleep 2
}
trap cleanup_vllm EXIT

# -----------------------------
# Helper: Wait for vLLM to be ready
# -----------------------------
wait_for_vllm() {
    local max_attempts="${1:-60}"
    echo "[vllm] Waiting for server to be ready..."
    for i in $(seq 1 "$max_attempts"); do
        if curl -fsS "${BASE_URL}/models" 2>/dev/null | grep -q "data"; then
            echo "[vllm] Server is ready!"
            return 0
        fi
        if ! kill -0 "$VLLM_PID" 2>/dev/null; then
            echo "[vllm] ERROR: Server process died"
            return 1
        fi
        echo "[vllm] Waiting... (${i}/${max_attempts})"
        sleep 5
    done
    echo "[vllm] ERROR: Server did not become ready in time"
    return 1
}

# -----------------------------
# Helper: Merge FSDP shards -> HF format
# -----------------------------
merge_ckpt() {
    local src_dir="$1"      # .../global_step_X/actor (FSDP)
    local dst_dir="$2"      # merged HF output dir

    # vLLM needs config.json; use that as "merged OK" indicator
    if [[ -f "${dst_dir}/config.json" ]]; then
        echo "[merge] Found merged HF checkpoint (config.json exists). Skipping merge:"
        echo "        ${dst_dir}"
        return 0
    fi

    echo "[merge] Merging FSDP shards -> HF"
    echo "        src: ${src_dir}"
    echo "        dst: ${dst_dir}"
    mkdir -p "$dst_dir"

    # NOTE: verl.model_merger merge writes into --target_dir; we want it to write exactly to dst_dir.
    # If your tool expects target_dir to be a parent, swap to a tmp parent and move into place.
    python -m verl.model_merger merge \
        --backend fsdp \
        --local_dir "${src_dir}" \
        --target_dir "${dst_dir}"

    if [[ ! -f "${dst_dir}/config.json" ]]; then
        echo "[merge] ERROR: merge completed but config.json not found in ${dst_dir}"
        echo "[merge] Contents:"
        ls -lah "${dst_dir}" || true
        return 1
    fi
}

# -----------------------------
# Main loop: Evaluate each checkpoint
# -----------------------------
TOTAL=${#CHECKPOINTS[@]}
CURRENT=0

for CKPT_PATH in "${CHECKPOINTS[@]}"; do
    CURRENT=$((CURRENT + 1))
    STEP_DIR="$(basename "$(dirname "$CKPT_PATH")")"     # global_step_XXX
    CKPT_NAME="$(basename "$CKPT_PATH")"                 # actor
    RUN_NAME="${STEP_DIR}_${CKPT_NAME}"                  # global_step_140_actor

    CKPT_OUTPUT_DIR="${OUTPUT_DIR}/${RUN_NAME}"
    mkdir -p "$CKPT_OUTPUT_DIR"
    VLLM_LOG="${CKPT_OUTPUT_DIR}/vllm_server.log"

    echo ""
    echo "=============================================="
    echo "[${CURRENT}/${TOTAL}] Evaluating: ${RUN_NAME}"
    echo "=============================================="

    if [[ -f "${CKPT_OUTPUT_DIR}/results.json" ]]; then
        echo "[skip] Already evaluated (found results.json). Skipping..."
        continue
    fi

    # Merge to HF dir first
    MERGED_CKPT_PATH="${MERGED_ROOT}/${STEP_DIR}/${CKPT_NAME}_merged"
    if ! merge_ckpt "${CKPT_PATH}" "${MERGED_CKPT_PATH}"; then
        echo "[error] Merge failed for ${RUN_NAME}. Skipping..."
        continue
    fi

    # Cleanup any existing server
    cleanup_vllm

    # Start vLLM server on merged path
    echo "[vllm] Starting server for merged checkpoint:"
    echo "       ${MERGED_CKPT_PATH}"
    echo "[vllm] Log: $VLLM_LOG"

    CUDA_VISIBLE_DEVICES="$CUDA_DEVICES" \
        vllm serve "$MERGED_CKPT_PATH" \
            --host "$HOST" \
            --port "$PORT" \
            --served-model-name "$MODEL_NAME" \
            --tensor-parallel-size "$TP" \
            --data-parallel-size "$DP" \
            >> "$VLLM_LOG" 2>&1 &
    VLLM_PID=$!

    echo "[vllm] Launched with PID: $VLLM_PID"

    if ! wait_for_vllm 60; then
        echo "[error] Failed to start vLLM for ${RUN_NAME}"
        echo "[error] Last 50 lines of log:"
        tail -50 "$VLLM_LOG" 2>/dev/null || true
        cleanup_vllm
        continue
    fi

    # Run evaluation
    echo ""
    echo "[eval] Running evaluation..."
    EVAL_LOG="${CKPT_OUTPUT_DIR}/eval.log"

    set +e
    python -m examples.bugs_refactor.run_generator_fixer_flow \
        --val_datasets ${VAL_DATASETS} \
        --model "$MODEL_NAME" \
        --base_url "${BASE_URL}" \
        --n_parallel ${N_PARALLEL} \
        --eval_pregenerated_only \
        --include_failed_test_output \
        --fixer_attempts_val ${FIXER_ATTEMPTS_VAL} \
        --temperature 0.0
        2>&1 | tee "$EVAL_LOG"
    EVAL_STATUS=${PIPESTATUS[0]}
    set -e

    if [[ $EVAL_STATUS -eq 0 ]]; then
        echo "[eval] ✅ Evaluation complete for ${RUN_NAME}"
    else
        echo "[eval] ❌ Evaluation failed for ${RUN_NAME} (exit code: $EVAL_STATUS)"
    fi

    cleanup_vllm
done

echo ""
echo "=============================================="
echo "All evaluations complete!"
echo "Results saved to: $OUTPUT_DIR"
echo "=============================================="
