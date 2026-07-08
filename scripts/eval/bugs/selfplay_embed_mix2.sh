#!/bin/bash
#SBATCH --partition=batch
#SBATCH --account=marlowe-m000123-pm05
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --mem=128GB
#SBATCH --cpus-per-task=64
#SBATCH --job-name="eval_selfplay_embed_mix_large_v2_pass4"
#SBATCH --output=eval_selfplay_embed_mix_large_v2_pass4.log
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

CKPT_DIR="$HOME/rllm/checkpoints/rllm-agent/1-20-large-embed-diff-mix-bcb-generator-fixer-qwen2.5-coder-7b-marlowe-merged"
OUT_DIR="./eval_outputs/selfplay_embed_mix_large_v2_temp0"
OUT_DIR1="./eval_outputs/selfplay_embed_mix_large_v2_temp0"
OUT_DIR2="./eval_outputs/selfplay_embed_mix_large_v2_pass4"

# python examples/bugs_refactor/eval_ckpts.py \
#   --parent_ckpt_dir $CKPT_DIR \
#   --ckpt_subdir actor_merged \
#   --outdir $OUT_DIR \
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
#   --outdir $OUT_DIR1 \
#   --run_generator_fixer_flow_py examples/bugs_refactor/run_generator_fixer_flow.py \
#   --val_datasets "bugbench:test_small bugbench_human:test_small bugbench_qwen7b_sampled:test_small bugbench_gpt-oss-20b_sampled:test_small" \
#   --n_tasks 256 --n_parallel 32 \
#   --tp 1 --dp 2 --max_model_len 16384 --gpu_mem_util 0.90 \
#   --fixer_attempts_val 1 \
#   --temperature 0.0 --top_p 1.0 \
#   --extra_flow_args=--include_failed_test_output \
#   --auto_port

python examples/bugs_refactor/eval_ckpts.py \
  --parent_ckpt_dir $CKPT_DIR \
  --ckpt_subdir actor_merged \
  --outdir $OUT_DIR2 \
  --run_generator_fixer_flow_py examples/bugs_refactor/run_generator_fixer_flow.py \
  --val_datasets "bugbench:test_small bugbench_human:test_small bugbench_qwen7b_sampled:test_small bugbench_gpt-oss-20b_sampled:test_small" \
  --n_tasks 256 --n_parallel 32 \
  --tp 1 --dp 2 --max_model_len 16384 --gpu_mem_util 0.90 \
  --fixer_attempts_val 4 \
  --temperature 0.6 --top_p 0.95 \
  --extra_flow_args=--include_failed_test_output \
  --auto_port