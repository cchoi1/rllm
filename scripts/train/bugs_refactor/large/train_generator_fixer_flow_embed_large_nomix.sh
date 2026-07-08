#!/bin/bash 
#SBATCH --partition=batch
#SBATCH --account=marlowe-m000123-pm04
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --mem=512GB
#SBATCH --cpus-per-task=100
#SBATCH --job-name="1-20_embed_diff_nomix_0.5_bcb_generator_fixer_qwen7b_large"
#SBATCH --output=1-20_embed_diff_nomix_0.5_bcb_generator_fixer_qwen7b_large.log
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

# export RUN_NAME="1-20-large-embed-diff-bcb-generator-fixer-qwen2.5-coder-7b-marlowe"
export RUN_NAME="1-20-large-embed-diff-bcb-generator-fixer-qwen2.5-coder-7b-marlowe-0.5"
TIMESTAMP="$(date +"%Y-%m-%d_%H-%M-%S")"
RUN_DIR="/scratch/m000123/context_manager_caroline/rllm/runs/${RUN_NAME}_${TIMESTAMP}"
mkdir -p "$RUN_DIR"

export WANDB_PROJECT="rllm-agent"
export WANDB_NAME=$RUN_NAME
export WANDB_DIR=$RUN_DIR
# export WANDB_RESUME="must"
# export WANDB_RUN_ID="2wvfbeil"

NUM_GPUS=8

# -----------------------------
# Training data size (optional)
# Set N_TRAIN_TASKS to limit training examples (useful for ablations)
# Leave empty or 0 to use the full dataset
# -----------------------------
N_TRAIN_TASKS=0                 # 0 = use all, or set e.g. 100, 500, 1000
TRAIN_DATA_SEED=42              # seed for reproducible subsampling
TRAIN_SPLIT="train_large"

# -----------------------------
# SSR-like knobs
# -----------------------------
FIXER_ATTEMPTS_TRAIN=4
FIXER_ATTEMPTS_VAL=1
GEN_REWARD_MODE="band"          # band|smooth|binary
SOLVE_RATE_BAND_LOW=0.25
SOLVE_RATE_BAND_HIGH=0.75
GEN_ALPHA_EXTREME=0.2
GEN_INVALID_BUG_REWARD=-1.0
FIXER_REWARD_PM1=false          # true => {-1,+1}, false => {0,1}
USE_PREGEN_BUGS_VAL=true
EPISODE_SUCCESS_MODE="bugfix"   # bugfix|codegen

INCLUDE_FAILED_TEST_OUTPUT=true

# -----------------------------
# Role-conditioned advantage options
# -----------------------------
FREEZE_GENERATOR=false
FREEZE_FIXER=false
USE_ROLE_ADVNORM=true

# -----------------------------
# Code-embedding auxiliary reward knobs
# -----------------------------
USE_CODE_EMBED_SIM=true
EMBED_REWARD_WEIGHT=1.0
EMBED_MODEL_NAME="voyage-code-3"
EMBED_TOPK=5
EMBED_INCLUDE_PROBLEM=false
EMBED_MODE="diff"              # diff|buggy

# Option 1: Pre-computed embedding pools (faster startup)
# Create with: python -m examples.bugs_refactor.run_generator_fixer_flow --save_code_embedding_target_pool <path>
TARGET_POOL_PATH="$HOME/rllm/large_human_qwen_gpt"             # e.g. "/nlp/scr/cchoi1/rllm/bugbench_human_train_embeddings_target"
NEG_POOL_PATH=""                # e.g. "/nlp/scr/cchoi1/rllm/bugbench_qwen7b_sampled_train_embeddings_target"

# Option 2: Build pools from datasets (if pool paths not provided)
# Format: "dataset1:split1,dataset2:split2" or just "dataset1,dataset2" (uses train split)
# If empty and target_datasets is set for training, will use those datasets for target pool
EMBED_TARGET_DATASETS="bugbench_human:train,bugbench_qwen7b_sampled:train,bugbench_gpt-oss-20b_sampled:train"
EMBED_NEGATIVE_DATASETS=""

# Margin scoring: disabled by default (just use target similarity)
USE_MARGIN=true
MARGIN_TEMPERATURE=5.0

# -----------------------------
# Dataset options
# Options: bigcodebench, kodcode, deepcoder, bugbench, bugbench_human, bugbench_adversarial
# -----------------------------
DATASET_NAME="bigcodebench_new"

# Optional: concatenate pregenerated-bug dataset into training
# TARGET_DATASET_NAME="bugbench_human"          # e.g. "bugbench_human"
# TARGET_DATASET_SPLIT="train"

EXTRA_ARGS=()
# if [[ -n "${TARGET_DATASET_NAME:-}" ]]; then
#   EXTRA_ARGS+=(+rllm.workflow.workflow_args.target_dataset_name="$TARGET_DATASET_NAME")
#   EXTRA_ARGS+=(+rllm.workflow.workflow_args.target_dataset_split="$TARGET_DATASET_SPLIT")
# fi

# -----------------------------
# Resume from checkpoint (optional)
# -----------------------------
RESUME_ARGS=()
# RESUME_PATH="$HOME/rllm/checkpoints/rllm-agent/1-20-large-embed-diff-bcb-generator-fixer-qwen2.5-coder-7b-marlowe/global_step_60"
# RESUME_ARGS+=(++trainer.resume_mode=resume_path)
# RESUME_ARGS+=(++trainer.resume_from_path="$RESUME_PATH")

python3 -m examples.bugs_refactor.train_generator_fixer_flow \
    hydra.run.dir="$RUN_DIR" \
    +trainer.save_dir="$RLLM_DIR/checkpoints/" \
    "${RESUME_ARGS[@]}" \
    rllm.stepwise_advantage.enable=True \
    rllm.stepwise_advantage.mode=per_step \
    rllm.stepwise_advantage.normalize_by_steps=True \
    rllm.workflow.use_workflow=True \
    rllm.workflow.n_parallel_tasks=128 \
    ++rllm.workflow.workflow_args.dataset_name=$DATASET_NAME \
    +rllm.workflow.workflow_args.fixer_attempts_train=$FIXER_ATTEMPTS_TRAIN \
    +rllm.workflow.workflow_args.fixer_attempts_val=$FIXER_ATTEMPTS_VAL \
    +rllm.workflow.workflow_args.generator_reward_mode=$GEN_REWARD_MODE \
    +rllm.workflow.workflow_args.solve_rate_band_low=$SOLVE_RATE_BAND_LOW \
    +rllm.workflow.workflow_args.solve_rate_band_high=$SOLVE_RATE_BAND_HIGH \
    +rllm.workflow.workflow_args.gen_alpha_extreme=$GEN_ALPHA_EXTREME \
    +rllm.workflow.workflow_args.gen_invalid_bug_reward=$GEN_INVALID_BUG_REWARD \
    +rllm.workflow.workflow_args.fixer_reward_pm1=$FIXER_REWARD_PM1 \
    +rllm.workflow.workflow_args.use_pregenerated_bugs_in_validation=$USE_PREGEN_BUGS_VAL \
    +rllm.workflow.workflow_args.episode_success_mode=$EPISODE_SUCCESS_MODE \
    +rllm.workflow.workflow_args.include_failed_test_output=$INCLUDE_FAILED_TEST_OUTPUT \
    +rllm.workflow.workflow_args.freeze_generator=$FREEZE_GENERATOR \
    +rllm.workflow.workflow_args.freeze_fixer=$FREEZE_FIXER \
    ++rllm.workflow.workflow_args.use_role_advnorm=$USE_ROLE_ADVNORM \
    +rllm.workflow.workflow_args.n_train_tasks=$N_TRAIN_TASKS \
    +rllm.workflow.workflow_args.train_data_seed=$TRAIN_DATA_SEED \
    +rllm.workflow.workflow_args.train_split=$TRAIN_SPLIT \
    +rllm.workflow.workflow_args.val_datasets='[bugbench_human:test_small,bugbench_qwen7b_sampled:test_small,bugbench_gpt-oss-20b_sampled:test_small]' \
    \
    +rllm.workflow.workflow_args.use_code_embedding_similarity=$USE_CODE_EMBED_SIM \
    +rllm.workflow.workflow_args.code_embedding_reward_weight=$EMBED_REWARD_WEIGHT \
    +rllm.workflow.workflow_args.code_embedding_model_name=$EMBED_MODEL_NAME \
    +rllm.workflow.workflow_args.code_embedding_top_k=$EMBED_TOPK \
    +rllm.workflow.workflow_args.code_embedding_include_problem=$EMBED_INCLUDE_PROBLEM \
    +rllm.workflow.workflow_args.code_embedding_embed_mode=$EMBED_MODE \
    +rllm.workflow.workflow_args.code_embedding_use_margin=$USE_MARGIN \
    +rllm.workflow.workflow_args.code_embedding_margin_temperature=$MARGIN_TEMPERATURE \
    +rllm.workflow.workflow_args.code_embedding_target_pool_path="$TARGET_POOL_PATH" \
    +rllm.workflow.workflow_args.code_embedding_negative_pool_path="$NEG_POOL_PATH" \
    ${TARGET_POOL_PATH:++rllm.workflow.workflow_args.code_embedding_target_pool_path="$TARGET_POOL_PATH"} \
    ${NEG_POOL_PATH:++rllm.workflow.workflow_args.code_embedding_negative_pool_path="$NEG_POOL_PATH"} \
    ${EMBED_TARGET_DATASETS:++rllm.workflow.workflow_args.code_embedding_target_datasets="'$EMBED_TARGET_DATASETS'"} \
    ${EMBED_NEGATIVE_DATASETS:++rllm.workflow.workflow_args.code_embedding_negative_datasets="'$EMBED_NEGATIVE_DATASETS'"} \
    \
    "${EXTRA_ARGS[@]}" \
    \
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
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=30000 \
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
    actor_rollout_ref.rollout.n=4 \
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
    trainer.project_name="$WANDB_PROJECT" \
    trainer.experiment_name="$WANDB_NAME" \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=$NUM_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.test_freq=10 \
    trainer.default_hdfs_dir=null \
    trainer.total_epochs=10