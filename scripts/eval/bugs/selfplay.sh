#!/bin/bash
#SBATCH --partition=batch
#SBATCH --account=marlowe-m000123-pm04
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64GB
#SBATCH --cpus-per-task=16
#SBATCH --job-name="eval_selfplay"
#SBATCH --output=eval_selfplay.log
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

RLLM_DIR=$(python3 -c "import rllm, os; print(os.path.dirname(os.path.dirname(rllm.__file__)))")
cd "$RLLM_DIR"

# CKPT_DIR="$HOME/rllm/checkpoints/rllm-agent/1-20-large-bcb-generator-fixer-qwen2.5-coder-7b-marlowe-v3-merged"
CKPT_DIR="$HOME/rllm/checkpoints/rllm-agent/large-bcb-generator-fixer-qwen2.5-coder-7b-marlowe-v3"
OUT_DIR="./eval_outputs/selfplay_large"
OUT_DIR1="./eval_outputs/selfplay_large_temp0"
OUT_DIR2="./eval_outputs/selfplay_large_pass4"

python examples/bugs_refactor/eval_ckpts.py \
  --parent_ckpt_dir $CKPT_DIR \
  --ckpt_subdir actor_merged \
  --outdir $OUT_DIR \
  --run_generator_fixer_flow_py examples/bugs_refactor/run_generator_fixer_flow.py \
  --val_datasets "bugbench_gpt-oss-20b_sampled:test_small" \
  --n_tasks 256 --n_parallel 32 \
  --tp 1 --max_model_len 16384 --gpu_mem_util 0.90 \
  --fixer_attempts_val 1 \
  --temperature 0.6 --top_p 0.95 \
  --extra_flow_args=--include_failed_test_output \
  --auto_port \
  --start_step 100 --end_step 140

# python examples/bugs_refactor/eval_ckpts.py \
#   --parent_ckpt_dir ~/rllm/checkpoints/rllm-agent/1-20-large-bcb-generator-fixer-qwen2.5-coder-7b-marlowe-v3-merged \
#   --ckpt_subdir actor_merged \
#   --outdir ./eval_outputs/selfplay \
#   --run_generator_fixer_flow_py examples/bugs_refactor/run_generator_fixer_flow.py \
#   --val_datasets "bugbench:test_small" \
#   --n_tasks 256 --n_parallel 32 \
#   --tp 1 --max_model_len 16384 --gpu_mem_util 0.90 \
#   --fixer_attempts_val 1 \
#   --temperature 0.6 --top_p 0.95 \
#   --extra_flow_args=--include_failed_test_output \
#   --auto_port

# python examples/bugs_refactor/eval_ckpts.py \
#   --parent_ckpt_dir $CKPT_DIR \
#   --ckpt_subdir actor_merged \
#   --outdir $OUT_DIR2 \
#   --run_generator_fixer_flow_py examples/bugs_refactor/run_generator_fixer_flow.py \
#   --val_datasets "bugbench:test_small bugbench_human:test_small bugbench_qwen7b_sampled:test_small bugbench_gpt-oss-20b_sampled:test_small" \
#   --n_tasks 256 --n_parallel 32 \
#   --tp 1 --max_model_len 16384 --gpu_mem_util 0.90 \
#   --fixer_attempts_val 4 \
#   --temperature 0.6 --top_p 0.95 \
#   --extra_flow_args=--include_failed_test_output \
#   --auto_port