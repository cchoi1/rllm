#!/bin/bash
#SBATCH --partition=batch
#SBATCH --account=marlowe-m000123-pm04
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --mem=128GB
#SBATCH --cpus-per-task=32
#SBATCH --job-name="deepcoder_1.5b_server_memory"
#SBATCH --output=deepcoder_1.5b_server_memory.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=cchoi1@stanford.edu
#SBATCH --exclude=n26

module load slurm
module load nvhpc
module load cudnn/cuda12/9.3.0.75
export CC=gcc
export CXX=g++

source /scratch/m000123/miniconda3/etc/profile.d/conda.sh
conda activate /scratch/m000123/envs/rllm
set -a; . ~/rllm/.env; set +a

set -x
echo "Node: $(hostname -s)"
nvidia-smi -L

# --- General runtime env (keep, but drop vLLM-specific vars) ---
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TOKENIZERS_PARALLELISM=false

MODEL="agentica-org/DeepCoder-1.5B-Preview"
PORT=12345
HOST="0.0.0.0"   # listen on all NICs
NUM_GPUS=2

RUN_DIR=/scratch/m000123/context_manager_caroline/rllm/runs/$(date +%m-%d-%H-%M)
mkdir -p "$RUN_DIR"
LOG="$RUN_DIR/sglang_server_memory.log"

# Advertise the endpoint for clients (SGLang serves a REST API; OpenAPI docs usually at /docs)
SERVER_HOST=$(hostname -f)   # e.g., n02.marlowe.stanford.edu
ENDPOINT_FILE=/scratch/m000123/context_manager_caroline/sglang_endpoint_memory.txt
echo "http://${SERVER_HOST}:${PORT}" | tee "$ENDPOINT_FILE"

# Launch SGLang server
export CUDA_VISIBLE_DEVICES=0,1
python -m sglang.launch_server \
  --model-path "$MODEL" \
  --dp-size "$NUM_GPUS" \
  --host "$HOST" \
  --port "$PORT" \
  2>&1 | tee -a "$LOG" &

SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

# Wait until server is ready (probe root and /docs)
BASE_URL="http://127.0.0.1:${PORT}"
for i in {1..30}; do
  if curl -fsS "${BASE_URL}/" >/dev/null || curl -fsS "${BASE_URL}/docs" >/dev/null; then
    echo "SGLang ready: ${BASE_URL}"
    break
  fi
  echo "Not ready yet... ($i/30)"; sleep 10
done

wait "$SERVER_PID"