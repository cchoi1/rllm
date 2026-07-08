#!/usr/bin/env bash
# train_generator_solver_flow.sh — runnable debug script (no SBATCH). Make executable: chmod +x train_generator_solver_flow.sh

set -euo pipefail

# Toggle extra verbosity: DEBUG=1 ./train_generator_solver_flow.sh
DEBUG="${DEBUG:-1}"
if [[ "$DEBUG" == "1" ]]; then
  set -x
fi

# -----------------------------
# Modules / compilers
# -----------------------------
if command -v module >/dev/null 2>&1; then
  module load slurm || true
  module load nvhpc || true
  module load cudnn/cuda12/9.3.0.75 || true
fi
export CC=gcc
export CXX=g++

# -----------------------------
# Conda / env
# -----------------------------
source /scratch/m000123/miniconda3/etc/profile.d/conda.sh
conda activate /scratch/m000123/envs/rllm2

set -a
source "$HOME/rllm/.env"
set +a

# -----------------------------
# vLLM / torch env
# -----------------------------
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"
export VLLM_USE_V1=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_ENGINE_ITERATION_TIMEOUT_S=1000000000
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HYDRA_FULL_ERROR=1

# -----------------------------
# Resolve repo dir + run dir
# -----------------------------
RLLM_DIR="$(
  python3 -c 'import rllm, os; print(os.path.dirname(os.path.dirname(rllm.__file__)))'
)"
cd "$RLLM_DIR"

RUN_NAME="deepcoder-generator-solver-qwen2.5-coder-7b-instruct-debug"
TIMESTAMP="$(date +"%Y-%m-%d_%H-%M-%S")"
RUN_DIR="/scratch/m000123/context_manager_caroline/rllm/runs/${RUN_NAME}_${TIMESTAMP}"
mkdir -p "$RUN_DIR"

# -----------------------------
# W&B
# -----------------------------
WANDB_PROJECT="rllm-agent"
WANDB_NAME="$RUN_NAME"
WANDB_DIR="$RUN_DIR"
export WANDB_PROJECT WANDB_NAME WANDB_DIR
# Optional resume:
# export WANDB_RUN_ID="faal28c7"
# export WANDB_RESUME=must

# -----------------------------
# Main command (as an array for safe quoting)
# -----------------------------
NUM_GPUS=2

CMD=(
  python3 -m examples.bugs.train_generator_solver_flow
  "hydra.run.dir=$RUN_DIR"
  "+trainer.save_dir=$RLLM_DIR/checkpoints/"

  # -----------------------------
  # Advantage / workflow plumbing
  # -----------------------------
  "rllm.workflow.use_workflow=True"
  "rllm.stepwise_advantage.enable=True"
  "rllm.stepwise_advantage.mode=per_step"
  "rllm.stepwise_advantage.normalize_by_steps=True"
  "algorithm.adv_estimator=grpo"

  # -----------------------------
  # Data
  # -----------------------------
  "data.train_batch_size=16"
  "data.val_batch_size=512"
  "data.max_prompt_length=8192"
  "data.max_response_length=8192"

  # -----------------------------
  # Model / PPO
  # -----------------------------
  "actor_rollout_ref.model.path=Qwen/Qwen2.5-Coder-7B-Instruct"
  "actor_rollout_ref.hybrid_engine=True"
  "actor_rollout_ref.actor.optim.lr=1e-6"
  "actor_rollout_ref.model.use_remove_padding=True"
  "actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean"
  "actor_rollout_ref.actor.ppo_mini_batch_size=8"
  "actor_rollout_ref.actor.use_dynamic_bsz=True"
  "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=30000"
  "actor_rollout_ref.actor.use_kl_loss=False"
  "actor_rollout_ref.actor.clip_ratio_high=0.28"
  "actor_rollout_ref.actor.kl_loss_coef=0.001"
  "actor_rollout_ref.actor.kl_loss_type=low_var_kl"
  "actor_rollout_ref.actor.ulysses_sequence_parallel_size=1"
  "actor_rollout_ref.model.enable_gradient_checkpointing=True"
  "actor_rollout_ref.actor.fsdp_config.param_offload=False"
  "actor_rollout_ref.actor.fsdp_config.optimizer_offload=False"

  # -----------------------------
  # vLLM rollout
  # -----------------------------
  "actor_rollout_ref.rollout.tensor_model_parallel_size=1"
  "actor_rollout_ref.rollout.name=vllm"
  "actor_rollout_ref.rollout.mode=async"
  "actor_rollout_ref.rollout.enforce_eager=False"
  "actor_rollout_ref.rollout.temperature=0.6"
  "actor_rollout_ref.rollout.top_p=0.95"
  "actor_rollout_ref.rollout.gpu_memory_utilization=0.9"

  # IMPORTANT: workflow already does K solver attempts internally; keep rollout.n=1 unless you want to multiply compute.
  "actor_rollout_ref.rollout.n=1"

  # Validation sampling (pass@k uses this n; your workflow also has solver_attempts_val)
  "actor_rollout_ref.rollout.val_kwargs.n=1"
  "actor_rollout_ref.rollout.val_kwargs.temperature=0.6"
  "actor_rollout_ref.rollout.val_kwargs.top_p=0.95"

  "actor_rollout_ref.ref.fsdp_config.param_offload=False"
  "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1"
  "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1"
  "actor_rollout_ref.actor.entropy_coeff=0"
  "algorithm.kl_ctrl.kl_coef=0.001"
  "rllm.mask_truncated_samples=False"

  # -----------------------------
  # NEW: GeneratorSolverWorkflow args (matches updated generator_solver_flow.py)
  # -----------------------------
  # Optional: add system prompts
  # "+rllm.workflow.workflow_args.generator_system_prompt=..."
  # "+rllm.workflow.workflow_args.solver_system_prompt=..."

  # Validation behavior
  "+rllm.workflow.workflow_args.use_pregenerated_bugs_in_validation=True"
  # Episode correctness definition: "bugfix" or "codegen"
  "+rllm.workflow.workflow_args.episode_success_mode=bugfix"
  # Optional extra codegen eval during validation (logs solver_codegen_pass)
  "+rllm.workflow.workflow_args.evaluate_codegen=True"

  # K attempts inside the workflow
  "+rllm.workflow.workflow_args.solver_attempts_train=8"
  "+rllm.workflow.workflow_args.solver_attempts_val=1"

  # Generator reward shaping (SSR-like)
  "+rllm.workflow.workflow_args.generator_reward_mode=band"
  "+rllm.workflow.workflow_args.solve_rate_band_low=0.05"
  "+rllm.workflow.workflow_args.solve_rate_band_high=0.25"
  "+rllm.workflow.workflow_args.gen_alpha_extreme=0.2"
  "+rllm.workflow.workflow_args.gen_invalid_bug_reward=-1.0"

  # Solver reward: False => {0,1}, True => {-1,+1}
  "+rllm.workflow.workflow_args.solver_reward_pm1=False"

  # -----------------------------
  # Trainer
  # -----------------------------
  "trainer.critic_warmup=0"
  "trainer.logger=['console','wandb']"
  "trainer.project_name=$WANDB_PROJECT"
  "trainer.experiment_name=$WANDB_NAME"
  "trainer.val_before_train=True"
  "trainer.n_gpus_per_node=$NUM_GPUS"
  "trainer.nnodes=1"
  "trainer.save_freq=5"
  "trainer.test_freq=1"
  "trainer.default_hdfs_dir=null"
  "trainer.total_epochs=10"
)

# Log everything to a file inside RUN_DIR (still echoes if DEBUG=1)
LOGFILE="$RUN_DIR/deepcoder_generator_solver.debug.log"
echo "RUN_DIR=$RUN_DIR" | tee -a "$LOGFILE"
echo "RLLM_DIR=$RLLM_DIR" | tee -a "$LOGFILE"
echo "WANDB_PROJECT=$WANDB_PROJECT WANDB_NAME=$WANDB_NAME WANDB_DIR=$WANDB_DIR" | tee -a "$LOGFILE"
echo "Launching command -> $LOGFILE"
"${CMD[@]}" 2>&1 | tee -a "$LOGFILE"

# -----------------------------
# Ray log tailing
# -----------------------------
LOGDIR="$(ls -td /tmp/"$USER"/ray_*/session_*/logs 2>/dev/null | head -n1 || true)"
if [[ -n "${LOGDIR:-}" ]]; then
  grep -nE "Traceback|ImportError|ModuleNotFoundError|OOM|CUDA" "$LOGDIR"/worker*.log 2>/dev/null | tail -n 60 || true
  grep -nE "Traceback|ImportError|ModuleNotFoundError" "$LOGDIR"/python-core-worker*.log 2>/dev/null | tail -n 60 || true
fi

python3 -m examples.bugs.train_generator_solver_flow \
"hydra.run.dir=/scratch/m000123/context_manager_caroline/rllm/runs/deepcoder-generator-solver-qwen2.5-coder-7b-instruct-debug_$(date +%Y-%m-%d_%H-%M-%S)" \
"+trainer.save_dir=$(python3 -c 'import rllm, os; print(os.path.dirname(os.path.dirname(rllm.__file__)) + "/checkpoints/")')" \
"rllm.workflow.use_workflow=True" \
"rllm.stepwise_advantage.enable=True" \
"rllm.stepwise_advantage.mode=per_step" \
"rllm.stepwise_advantage.normalize_by_steps=True" \
"algorithm.adv_estimator=grpo" \
"data.train_batch_size=16" \
"data.val_batch_size=512" \
"data.max_prompt_length=8192" \
"data.max_response_length=8192" \
"actor_rollout_ref.model.path=Qwen/Qwen2.5-Coder-7B-Instruct" \
"actor_rollout_ref.hybrid_engine=True" \
"actor_rollout_ref.actor.optim.lr=1e-6" \
"actor_rollout_ref.model.use_remove_padding=True" \
"actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean" \
"actor_rollout_ref.actor.ppo_mini_batch_size=8" \
"actor_rollout_ref.actor.use_dynamic_bsz=True" \
"actor_rollout_ref.actor.ppo_max_token_len_per_gpu=30000" \
"actor_rollout_ref.actor.use_kl_loss=False" \
"actor_rollout_ref.actor.clip_ratio_high=0.28" \
"actor_rollout_ref.actor.kl_loss_coef=0.001" \
"actor_rollout_ref.actor.kl_loss_type=low_var_kl" \
"actor_rollout_ref.actor.ulysses_sequence_parallel_size=1" \
"actor_rollout_ref.model.enable_gradient_checkpointing=True" \
"actor_rollout_ref.actor.fsdp_config.param_offload=False" \
"actor_rollout_ref.actor.fsdp_config.optimizer_offload=False" \
"actor_rollout_ref.rollout.tensor_model_parallel_size=1" \
"actor_rollout_ref.rollout.name=vllm" \
"actor_rollout_ref.rollout.mode=async" \
"actor_rollout_ref.rollout.enforce_eager=False" \
"actor_rollout_ref.rollout.temperature=0.6" \
"actor_rollout_ref.rollout.top_p=0.95" \
"actor_rollout_ref.rollout.gpu_memory_utilization=0.9" \
"actor_rollout_ref.rollout.n=1" \
"actor_rollout_ref.rollout.val_kwargs.n=1" \
"actor_rollout_ref.rollout.val_kwargs.temperature=0.6" \
"actor_rollout_ref.rollout.val_kwargs.top_p=0.95" \
"actor_rollout_ref.ref.fsdp_config.param_offload=False" \
"actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1" \
"actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1" \
"actor_rollout_ref.actor.entropy_coeff=0" \
"algorithm.kl_ctrl.kl_coef=0.001" \
"rllm.mask_truncated_samples=False" \
"+rllm.workflow.workflow_args.use_pregenerated_bugs_in_validation=True" \
"+rllm.workflow.workflow_args.episode_success_mode=bugfix" \
"+rllm.workflow.workflow_args.evaluate_codegen=True" \
"+rllm.workflow.workflow_args.solver_attempts_train=8" \
"+rllm.workflow.workflow_args.solver_attempts_val=1" \
"+rllm.workflow.workflow_args.generator_reward_mode=band" \
"+rllm.workflow.workflow_args.solve_rate_band_low=0.05" \
"+rllm.workflow.workflow_args.solve_rate_band_high=0.25" \
"+rllm.workflow.workflow_args.gen_alpha_extreme=0.2" \
"+rllm.workflow.workflow_args.gen_invalid_bug_reward=-1.0" \
"+rllm.workflow.workflow_args.solver_reward_pm1=False" \
"trainer.critic_warmup=0" \
"trainer.logger=['console','wandb']" \
"trainer.project_name=${WANDB_PROJECT:-rllm-agent}" \
"trainer.experiment_name=${WANDB_NAME:-deepcoder-generator-solver-qwen2.5-coder-7b-instruct-debug}" \
"trainer.val_before_train=True" \
"trainer.n_gpus_per_node=${NUM_GPUS:-2}" \
"trainer.nnodes=1" \
"trainer.save_freq=5" \
"trainer.test_freq=1" \
"trainer.default_hdfs_dir=null" \
"trainer.total_epochs=10"
