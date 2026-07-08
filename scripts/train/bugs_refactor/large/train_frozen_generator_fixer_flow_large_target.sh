#!/bin/bash 
#SBATCH --partition=batch
#SBATCH --account=marlowe-m000123-pm04
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --mem=512GB
#SBATCH --cpus-per-task=100
#SBATCH --job-name="large_bcb_target_frozen_generator_fixer_qwen7b"
#SBATCH --output=large_bcb_target_frozen_generator_fixer_qwen7b.log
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

export RUN_NAME="large-bcb-target-frozen-generator-fixer-qwen2.5-coder-7b-marlowe"
TIMESTAMP="$(date +"%Y-%m-%d_%H-%M-%S")"
RUN_DIR="/scratch/m000123/context_manager_caroline/rllm/runs/${RUN_NAME}_${TIMESTAMP}"
mkdir -p "$RUN_DIR"

NUM_GPUS=8

# -----------------------------
# Training data size (optional)
# Set N_TRAIN_TASKS to limit training examples (useful for ablations)
# Leave empty or 0 to use the full dataset
# -----------------------------
N_TRAIN_TASKS=0                 # 0 = use all, or set e.g. 100, 500, 1000
TRAIN_DATA_SEED=42              # seed for reproducible subsampling
TRAIN_SPLIT="train"

# -----------------------------
# Dataset configuration
# Options: bigcodebench, kodcode, deepcoder, bugbench, bugbench_human, bugbench_adversarial
# -----------------------------
DATASET_NAME="bigcodebench_plus_bugbench_human_plus_bugbench_qwen7b_sampled_plus_bugbench_gpt-oss-20b_sampled"

export WANDB_PROJECT="rllm-agent"
export WANDB_NAME=$RUN_NAME
export WANDB_DIR=$RUN_DIR
# export WANDB_RESUME=must
# export WANDB_RUN_ID="s7pw9x0i"


# -----------------------------
# Fixer knobs
# -----------------------------
FIXER_REWARD_PM1=false          # true => {-1,+1}, false => {0,1}
USE_PREGEN_BUGS_VAL=true

# -----------------------------
# Frozen generator knobs
# -----------------------------
GENERATOR_MODEL="Qwen/Qwen2.5-Coder-7B-Instruct"
GENERATOR_BASE_URL="http://n09:32000/v1"
GENERATOR_TEMPERATURE=0.6
GENERATOR_TOP_P=0.95

# -----------------------------
# Fixer prompt options
# -----------------------------
INCLUDE_FAILED_TEST_OUTPUT=true  # true => include failed unit test output in fixer prompts
EVALUATE_CODEGEN=true            # true => also evaluate fixer on regular code generation (val-mode only)

python3 -m examples.bugs_refactor.train_frozen_generator_fixer_flow \
    hydra.run.dir="$RUN_DIR" \
    +trainer.save_dir="$RLLM_DIR/checkpoints/" \
    rllm.stepwise_advantage.enable=True \
    rllm.stepwise_advantage.mode=per_step \
    rllm.stepwise_advantage.normalize_by_steps=True \
    rllm.workflow.use_workflow=True \
    rllm.workflow.n_parallel_tasks=128 \
    ++rllm.workflow.workflow_args.dataset_name=$DATASET_NAME \
    +rllm.workflow.workflow_args.fixer_reward_pm1=$FIXER_REWARD_PM1 \
    +rllm.workflow.workflow_args.use_pregenerated_bugs_in_validation=$USE_PREGEN_BUGS_VAL \
    +rllm.workflow.workflow_args.include_failed_test_output=$INCLUDE_FAILED_TEST_OUTPUT \
    +rllm.workflow.workflow_args.evaluate_codegen=$EVALUATE_CODEGEN \
    +rllm.workflow.workflow_args.generator_model=$GENERATOR_MODEL \
    +rllm.workflow.workflow_args.generator_base_url=$GENERATOR_BASE_URL \
    +rllm.workflow.workflow_args.generator_temperature=$GENERATOR_TEMPERATURE \
    +rllm.workflow.workflow_args.generator_top_p=$GENERATOR_TOP_P \
    +rllm.workflow.workflow_args.n_train_tasks=$N_TRAIN_TASKS \
    +rllm.workflow.workflow_args.train_data_seed=$TRAIN_DATA_SEED \
    +rllm.workflow.workflow_args.train_split=$TRAIN_SPLIT \
    +rllm.workflow.workflow_args.val_datasets='[bugbench_human:test_small,bugbench_qwen7b_sampled:test_small,bugbench_gpt-oss-20b_sampled:test_small]' \
    algorithm.adv_estimator=grpo \
    data.train_batch_size=64 \
    data.val_batch_size=256 \
    data.max_prompt_length=8192 \
    data.max_response_length=2048 \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-Coder-7B-Instruct \
    actor_rollout_ref.hybrid_engine=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=24000 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode="async" \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.temperature=0.6 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.entropy_coeff=0 \
    algorithm.kl_ctrl.kl_coef=0.001 \
    rllm.mask_truncated_samples=False \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name=$WANDB_PROJECT \
    trainer.experiment_name=$WANDB_NAME \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=$NUM_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.test_freq=10 \
    trainer.default_hdfs_dir=null \
    trainer.total_epochs=10