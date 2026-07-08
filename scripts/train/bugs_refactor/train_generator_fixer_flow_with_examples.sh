#!/bin/bash 
#SBATCH --partition=batch
#SBATCH --account=marlowe-m000123-pm04
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --mem=512GB
#SBATCH --cpus-per-task=100
#SBATCH --job-name="with_examples_bcb_generator_fixer_qwen7b"
#SBATCH --output=with_examples_bcb_generator_fixer_qwen7b.log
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

export RUN_NAME="with-examples-bcb-generator-fixer-qwen2.5-coder-7b-marlowe"
TIMESTAMP="$(date +"%Y-%m-%d_%H-%M-%S")"
RUN_DIR="/scratch/m000123/context_manager_caroline/rllm/runs/${RUN_NAME}_${TIMESTAMP}"
mkdir -p "$RUN_DIR"

export WANDB_PROJECT="${WANDB_PROJECT:-rllm-agent}"
export WANDB_NAME="${WANDB_NAME:-$RUN_NAME}"
export WANDB_DIR="${WANDB_DIR:-$RUN_DIR}"
export WANDB_RESUME="must"
export WANDB_RUN_ID="dxbcsttg"

NUM_GPUS=8

# -----------------------------
# SSR-like knobs (match GeneratorFixerWorkflow + train script)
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

# -----------------------------
# Fixer prompt options
# -----------------------------
INCLUDE_FAILED_TEST_OUTPUT=true  # true => include failed unit test output in fixer prompts

# -----------------------------
# Role-conditioned advantage options
# -----------------------------
FREEZE_GENERATOR=false          # true => zero out generator advantages (train fixer only)
FREEZE_FIXER=false              # true => zero out fixer advantages (train generator only)
USE_ROLE_ADVNORM=true           # true => normalize advantages per role (PAG-style)

# =============================================================================
# Generator Example Bugs Configuration (NEW)
# =============================================================================
# Include few-shot examples of target bugs in the generator prompt to guide
# bug generation towards a specific style (e.g., human-like bugs).
#
# Options:
#   GENERATOR_EXAMPLE_BUGS_DATASET: Dataset name to load example bugs from
#                                   (e.g., bugbench_human, bugbench_adversarial)
#   GENERATOR_EXAMPLE_BUGS_SPLIT:   Split of the example bugs dataset (default: train)
#   GENERATOR_N_EXAMPLE_BUGS:       Number of examples to include in prompt (default: 3)
# =============================================================================
GENERATOR_EXAMPLE_BUGS_DATASET="bugbench_human"  # Dataset with human-written bugs
GENERATOR_EXAMPLE_BUGS_SPLIT="train"
GENERATOR_N_EXAMPLE_BUGS=3

# -----------------------------
# Optional: concatenate a pregenerated-bug dataset into training
# -----------------------------
EXTRA_ARGS=()
if [[ -n "${HUMAN_BUG_DATASET_NAME:-}" ]]; then
  EXTRA_ARGS+=(+rllm.workflow.workflow_args.human_bug_dataset_name="$HUMAN_BUG_DATASET_NAME")
  EXTRA_ARGS+=(+rllm.workflow.workflow_args.human_bug_dataset_split="${HUMAN_BUG_DATASET_SPLIT:-train}")
fi
if [[ -n "${COMBINED_TRAIN_DATASET_NAME:-}" ]]; then
  EXTRA_ARGS+=(+rllm.workflow.workflow_args.combined_train_dataset_name="$COMBINED_TRAIN_DATASET_NAME")
fi

python3 -m examples.bugs_refactor.train_generator_fixer_flow \
    hydra.run.dir="$RUN_DIR" \
    +trainer.save_dir="/scr/biggest/cchoi1/rllm/checkpoints/" \
    ++trainer.resume_mode=resume_path \
    ++trainer.resume_from_path="$HOME/rllm/checkpoints/rllm-agent/with-examples-bcb-generator-fixer-qwen2.5-coder-7b-marlowe/global_step_60" \
    rllm.stepwise_advantage.enable=True \
    rllm.stepwise_advantage.mode=per_step \
    rllm.stepwise_advantage.normalize_by_steps=True \
    rllm.workflow.use_workflow=True \
    rllm.workflow.n_parallel_tasks=128 \
    ++rllm.workflow.workflow_args.dataset_name=bigcodebench \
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
    +rllm.workflow.workflow_args.val_datasets='[bugbench_human:test,bugbench_qwen7b_sampled:test]' \
    +rllm.workflow.workflow_args.generator_example_bugs_dataset=$GENERATOR_EXAMPLE_BUGS_DATASET \
    +rllm.workflow.workflow_args.generator_example_bugs_split=$GENERATOR_EXAMPLE_BUGS_SPLIT \
    +rllm.workflow.workflow_args.generator_n_example_bugs=$GENERATOR_N_EXAMPLE_BUGS \
    "${EXTRA_ARGS[@]}" \
    algorithm.adv_estimator=grpo \
    data.train_batch_size=64 \
    data.val_batch_size=256 \
    data.max_prompt_length=8192 \
    data.max_response_length=8192 \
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
    trainer.project_name=$WANDB_PROJECT \
    trainer.experiment_name=$WANDB_NAME \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=$NUM_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.test_freq=10 \
    trainer.default_hdfs_dir=null \
    trainer.total_epochs=10