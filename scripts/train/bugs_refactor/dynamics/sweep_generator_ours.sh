#!/bin/bash 
#SBATCH --partition=batch
#SBATCH --account=marlowe-m000123-pm04
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --mem=256GB
#SBATCH --cpus-per-task=64
#SBATCH --job-name="sweep_generator_ours_step40"
#SBATCH --output=sweep_generator_ours_step40.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=cchoi1@stanford.edu

# --- Modules / compilers: avoid NVHPC so Triton uses gcc/clang
module load slurm 
module load nvhpc 
module load cudnn/cuda12/9.3.0.75 
export CC=gcc
export CXX=g++

# --- Conda / env
source /scratch/m000123/miniconda3/etc/profile.d/conda.sh
conda activate /scratch/m000123/envs/rllm2
set -a
source ~/rllm/.env
set +a

RLLM_DIR=$(python3 -c "import rllm; import os; print(os.path.dirname(os.path.dirname(rllm.__file__)))")
cd "$RLLM_DIR"

python examples/bugs_refactor/sweep_one_side_ckpts.py \
    --run_script examples/bugs_refactor/run_generator_fixer_flow.py \
    --served_model_name Qwen/Qwen2.5-Coder-7B-Instruct \
    --sweep generator \
    --fixed_fixer_ckpt ~/rllm/checkpoints/rllm-agent/large-embed-diff-qwen7b-target-bcb-generator-fixer-qwen2.5-coder-7b-marlowe/merged_hf/global_step_40 \
    --generator_ckpt_parent_dir ~/rllm/checkpoints/rllm-agent/large-embed-diff-qwen7b-target-bcb-generator-fixer-qwen2.5-coder-7b-marlowe/merged_hf \
    --vllm_log_dir logs/vllm_sweep_generator_ours \
    --gen_port 33000 --fix_port 34000 --tp 1 \
    --gen_cuda_visible_devices 0 --fix_cuda_visible_devices 1 \
    -- \
    --val_datasets bigcodebench:test_small \
    --n_parallel 32 \
    --save_results --output_dir logs/sweep_generator_ours --print_samples 0