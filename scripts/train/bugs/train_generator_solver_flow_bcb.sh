#!/bin/bash
#SBATCH --partition=batch
#SBATCH --account=marlowe-m000123-pm04
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --mem=512GB
#SBATCH --cpus-per-task=100
#SBATCH --job-name="bcb_generator_solver_rolecond"
#SBATCH --output=bcb_generator_solver_rolecond.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=cchoi1@stanford.edu
#SBATCH --exclude=n14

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

export RUN_NAME="bcb-generator-solver-ssr-qwen2.5-coder-7b-instruct"
TIMESTAMP="$(date +"%Y-%m-%d_%H-%M-%S")"
RUN_DIR="/scratch/m000123/context_manager_caroline/rllm/runs/${RUN_NAME}_${TIMESTAMP}"
mkdir -p "$RUN_DIR"

# ------------------------------
# W&B
# ------------------------------
export WANDB_PROJECT="rllm-agent"
export WANDB_NAME="$RUN_NAME"
export WANDB_DIR="$RUN_DIR"
# export WANDB_RUN_ID="faal28c7"
# export WANDB_RESUME=must

NUM_GPUS=8

# -----------------------------
# SSR-like knobs (match GeneratorSolverWorkflow + train script)
# -----------------------------
SOLVER_ATTEMPTS_TRAIN=8
SOLVER_ATTEMPTS_VAL=1
GEN_REWARD_MODE="band"          # band|smooth|binary
SOLVE_RATE_BAND_LOW=0.125
SOLVE_RATE_BAND_HIGH=0.625
GEN_ALPHA_EXTREME=0.2
GEN_INVALID_BUG_REWARD=-1.0
SOLVER_REWARD_PM1=false         # true => {-1,+1}, false => {0,1}
USE_PREGEN_BUGS_VAL=true
EPISODE_SUCCESS_MODE="bugfix"   # bugfix|codegen

# -----------------------------
# Solver prompt options
# -----------------------------
INCLUDE_FAILED_TEST_OUTPUT=true  # true => include failed unit test output in solver prompts

# -----------------------------
# Role-conditioned advantage options
# -----------------------------
FREEZE_GENERATOR=false          # true => zero out generator advantages (train solver only)
FREEZE_SOLVER=false             # true => zero out solver advantages (train generator only)
USE_ROLE_ADVNORM=true          # true => normalize advantages per role (PAG-style)

# -----------------------------
# Optional: concatenate a pregenerated-bug dataset into training
# Example:
#   export HUMAN_BUG_DATASET_NAME="bugbench"
#   export HUMAN_BUG_DATASET_SPLIT="train0.5"
# -----------------------------
EXTRA_ARGS=()
if [[ -n "${HUMAN_BUG_DATASET_NAME:-}" ]]; then
  EXTRA_ARGS+=(+rllm.workflow.workflow_args.human_bug_dataset_name="$HUMAN_BUG_DATASET_NAME")
  EXTRA_ARGS+=(+rllm.workflow.workflow_args.human_bug_dataset_split="${HUMAN_BUG_DATASET_SPLIT:-train}")
fi
if [[ -n "${COMBINED_TRAIN_DATASET_NAME:-}" ]]; then
  EXTRA_ARGS+=(+rllm.workflow.workflow_args.combined_train_dataset_name="$COMBINED_TRAIN_DATASET_NAME")
fi

python3 -m examples.bugs.train_generator_solver_flow_bcb \
    hydra.run.dir="$RUN_DIR" \
    +trainer.save_dir="/scr/biggest/cchoi1/rllm/checkpoints/" \
    rllm.stepwise_advantage.enable=True \
    rllm.stepwise_advantage.mode=per_step \
    rllm.stepwise_advantage.normalize_by_steps=True \
    rllm.workflow.use_workflow=True \
    rllm.workflow.n_parallel_tasks=128 \
    +rllm.workflow.workflow_args.solver_attempts_train=$SOLVER_ATTEMPTS_TRAIN \
    +rllm.workflow.workflow_args.solver_attempts_val=$SOLVER_ATTEMPTS_VAL \
    +rllm.workflow.workflow_args.generator_reward_mode=$GEN_REWARD_MODE \
    +rllm.workflow.workflow_args.solve_rate_band_low=$SOLVE_RATE_BAND_LOW \
    +rllm.workflow.workflow_args.solve_rate_band_high=$SOLVE_RATE_BAND_HIGH \
    +rllm.workflow.workflow_args.gen_alpha_extreme=$GEN_ALPHA_EXTREME \
    +rllm.workflow.workflow_args.gen_invalid_bug_reward=$GEN_INVALID_BUG_REWARD \
    +rllm.workflow.workflow_args.solver_reward_pm1=$SOLVER_REWARD_PM1 \
    +rllm.workflow.workflow_args.use_pregenerated_bugs_in_validation=$USE_PREGEN_BUGS_VAL \
    +rllm.workflow.workflow_args.episode_success_mode=$EPISODE_SUCCESS_MODE \
    +rllm.workflow.workflow_args.include_failed_test_output=$INCLUDE_FAILED_TEST_OUTPUT \
    +rllm.workflow.workflow_args.freeze_generator=$FREEZE_GENERATOR \
    +rllm.workflow.workflow_args.freeze_solver=$FREEZE_SOLVER \
    ++rllm.workflow.workflow_args.use_role_advnorm=$USE_ROLE_ADVNORM \
    +rllm.workflow.workflow_args.val_datasets='[bugbench:test,adversarial_bugbench:test,bugbench_qwen7b_sampled:test,bugbench_gpt-oss-20b_sampled:test]' \
    "${EXTRA_ARGS[@]}" \
    algorithm.adv_estimator=grpo \
    data.train_batch_size=128 \
    data.val_batch_size=256 \
    data.max_prompt_length=8192 \
    data.max_response_length=8192 \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-Coder-7B-Instruct \
    actor_rollout_ref.hybrid_engine=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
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
    actor_rollout_ref.rollout.gpu_memory_utilization=0.85 \
    actor_rollout_ref.rollout.n=1 \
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
    trainer.val_before_train=True \
    trainer.n_gpus_per_node=$NUM_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=5 \
    trainer.test_freq=5 \
    trainer.default_hdfs_dir=null \
    trainer.total_epochs=10