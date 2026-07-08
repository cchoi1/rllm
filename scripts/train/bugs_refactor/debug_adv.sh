#!/bin/bash 
#SBATCH --partition=batch
#SBATCH --account=marlowe-m000123-pm04
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --mem=128GB
#SBATCH --cpus-per-task=32
#SBATCH --job-name="debug_adv"
#SBATCH --output=debug_adv.log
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

# --- vLLM / torch env
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"
export VLLM_USE_V1=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_ENGINE_ITERATION_TIMEOUT_S=1000000000
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HYDRA_FULL_ERROR=1

RLLM_DIR=$(python3 -c "import rllm; import os; print(os.path.dirname(os.path.dirname(rllm.__file__)))")
cd "$RLLM_DIR"

export RUN_NAME="debug-marlowe"
TIMESTAMP="$(date +"%Y-%m-%d_%H-%M-%S")"
RUN_DIR="/scratch/m000123/context_manager_caroline/rllm/runs/${RUN_NAME}_${TIMESTAMP}"
mkdir -p "$RUN_DIR"

python3 -m examples.bugs_refactor.train_generator_fixer_flow \
    rllm.workflow.use_workflow=True \
    rllm.workflow.n_parallel_tasks=4 \
    ++rllm.workflow.workflow_args.dataset_name=bigcodebench \
    +rllm.workflow.workflow_args.n_fixes=2 \
    algorithm.adv_estimator=grpo \
    data.train_batch_size=4 \
    data.val_batch_size=4 \
    data.max_prompt_length=2048 \
    data.max_response_length=2048 \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-Coder-7B-Instruct \
    actor_rollout_ref.hybrid_engine=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=2 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=10000 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.temperature=0.6 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    trainer.logger=['console'] \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.total_epochs=1 \
    trainer.val_before_train=False