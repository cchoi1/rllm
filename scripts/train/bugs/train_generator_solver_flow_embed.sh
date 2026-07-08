#!/bin/bash 
#SBATCH --partition=batch
#SBATCH --account=marlowe-m000123-pm04
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --mem=512GB
#SBATCH --cpus-per-task=100
#SBATCH --job-name="bcb_generator_solver_embed"
#SBATCH --output=bcb_generator_solver_embed.log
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

export RUN_NAME="bcb-embed-generator-solver"
TIMESTAMP="$(date +"%Y-%m-%d_%H-%M-%S")"
RUN_DIR="/scratch/m000123/context_manager_caroline/rllm/runs/${RUN_NAME}_${TIMESTAMP}"
mkdir -p "$RUN_DIR"

export WANDB_PROJECT="rllm-agent"
export WANDB_NAME=$RUN_NAME
export WANDB_DIR=$RUN_DIR

NUM_GPUS=8

# -----------------------------
# SSR-like knobs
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

INCLUDE_FAILED_TEST_OUTPUT=true

# -----------------------------
# Role-conditioned advantage options
# -----------------------------
FREEZE_GENERATOR=false
FREEZE_SOLVER=false
USE_ROLE_ADVNORM=true

# -----------------------------
# Code-embedding auxiliary reward knobs
# (Assumes your GeneratorSolverWorkflow supports these workflow_args keys)
# -----------------------------
USE_CODE_EMBED_SIM=true
EMBED_REWARD_WEIGHT=0.20
EMBED_MODEL_NAME="voyage-code-3"
EMBED_TOPK=20
EMBED_INCLUDE_PROBLEM=true

# Option A (recommended): load precomputed pools if you have them
#   - created via examples/bugs/code_embedding.py ReferencePool.save()
TARGET_POOL_PATH=""    # e.g. "/nlp/scr/cchoi1/rllm/emb_pools/bugbench_test_pool"
NEG_POOL_PATH=""       # e.g. "/nlp/scr/cchoi1/rllm/emb_pools/neg_pool"

# Option B: build pools from datasets on startup
TARGET_BUG_DATASET="bugbench"
TARGET_BUG_SPLIT="train"
NEG_BUG_DATASET="bugbench_qwen7b_sampled"
NEG_BUG_SPLIT="train"
MAX_TARGET_ITEMS=2000
MAX_NEG_ITEMS=2000

# Margin scoring (target_score - negative_score) -> sigmoid(temp * margin)
USE_MARGIN=true
MARGIN_TEMPERATURE=10.0

# Optional: concatenate pregenerated-bug dataset into training
EXTRA_ARGS=()
if [[ -n "${HUMAN_BUG_DATASET_NAME:-}" ]]; then
  EXTRA_ARGS+=(+rllm.workflow.workflow_args.human_bug_dataset_name="$HUMAN_BUG_DATASET_NAME")
  EXTRA_ARGS+=(+rllm.workflow.workflow_args.human_bug_dataset_split="${HUMAN_BUG_DATASET_SPLIT:-train}")
fi
if [[ -n "${COMBINED_TRAIN_DATASET_NAME:-}" ]]; then
  EXTRA_ARGS+=(+rllm.workflow.workflow_args.combined_train_dataset_name="$COMBINED_TRAIN_DATASET_NAME")
fi

# If you want to resume, uncomment and set RESUME_PATH
# RESUME_PATH="/nlp/scr/cchoi1/rllm/checkpoints/rllm-agent/.../global_step_30"
RESUME_ARGS=()
# RESUME_ARGS+=(++trainer.resume_mode=resume_path)
# RESUME_ARGS+=(++trainer.resume_from_path="$RESUME_PATH")

python3 -m examples.bugs.train_generator_solver_embed \
    hydra.run.dir="$RUN_DIR" \
    +trainer.save_dir="$RLLM_DIR/checkpoints/" \
    "${RESUME_ARGS[@]}" \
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
    \
    +rllm.workflow.workflow_args.use_code_embedding_similarity=$USE_CODE_EMBED_SIM \
    +rllm.workflow.workflow_args.code_embedding_reward_weight=$EMBED_REWARD_WEIGHT \
    +rllm.workflow.workflow_args.code_embedding_model_name=$EMBED_MODEL_NAME \
    +rllm.workflow.workflow_args.code_embedding_top_k=$EMBED_TOPK \
    +rllm.workflow.workflow_args.code_embedding_include_problem=$EMBED_INCLUDE_PROBLEM \
    +rllm.workflow.workflow_args.code_embedding_use_margin=$USE_MARGIN \
    +rllm.workflow.workflow_args.code_embedding_margin_temperature=$MARGIN_TEMPERATURE \
    \
    +rllm.workflow.workflow_args.code_embedding_target_pool_path="$TARGET_POOL_PATH" \
    +rllm.workflow.workflow_args.code_embedding_negative_pool_path="$NEG_POOL_PATH" \
    +rllm.workflow.workflow_args.code_embedding_target_bug_dataset="$TARGET_BUG_DATASET" \
    +rllm.workflow.workflow_args.code_embedding_target_bug_split="$TARGET_BUG_SPLIT" \
    +rllm.workflow.workflow_args.code_embedding_negative_bug_dataset="$NEG_BUG_DATASET" \
    +rllm.workflow.workflow_args.code_embedding_negative_bug_split="$NEG_BUG_SPLIT" \
    +rllm.workflow.workflow_args.code_embedding_max_target_items=$MAX_TARGET_ITEMS \
    +rllm.workflow.workflow_args.code_embedding_max_negative_items=$MAX_NEG_ITEMS \
    \
    "${EXTRA_ARGS[@]}" \
    \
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
    trainer.project_name="$WANDB_PROJECT" \
    trainer.experiment_name="$WANDB_NAME" \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=$NUM_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.test_freq=10 \
    trainer.default_hdfs_dir=null \
    trainer.total_epochs=10