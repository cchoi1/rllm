#!/bin/bash
#SBATCH --partition=sphinx
#SBATCH --account=nlp
#SBATCH --time=120:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --mem=512GB
#SBATCH --cpus-per-task=100
#SBATCH --job-name="bugs_gen_gpt_oss_20b_solver"
#SBATCH --output=bugs_gen_gpt_oss_20b_solver.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=cchoi1@stanford.edu
#SBATCH --exclude=sphinx[1-2]

# Load conda environment
source /nlp/scr/cchoi1/miniconda3/etc/profile.d/conda.sh
conda activate rllm2
cd /nlp/scr/cchoi1/rllm

# Load env vars (optional; not required for local vLLM solver)
set -a
. /nlp/scr/cchoi1/LiveCodeBench/.env
set +a

set -x

# Print GPU info
srun -l bash -c 'echo "Node: $(hostname -s)"; nvidia-smi -L'

# --- vLLM / torch env
unset ROCR_VISIBLE_DEVICES ROCM_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"
export VLLM_USE_V1=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_ENGINE_ITERATION_TIMEOUT_S=1000000000
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HYDRA_FULL_ERROR=1
export RAY_DISABLE_DASHBOARD=1

# clean any previous instances and stray shared dirs
ray stop -f || true
pkill -9 -f "ray::" || true
rm -rf "/tmp/$USER"/ray_* 2>/dev/null || true
export RAY_TMPDIR="/scr/biggest/cchoi1/ray"
export TMPDIR="/scr/biggest/cchoi1/tmp"
mkdir -p "$RAY_TMPDIR" "$TMPDIR"
chmod 700 "$RAY_TMPDIR" "$TMPDIR"
export RAY_object_store_allow_fallback_to_memory=1

# NOTE: Avoid `python3 -c ...` here because our environment prints extra lines
# (e.g., "User customization applied."), which can corrupt Hydra overrides.
RLLM_DIR="$(pwd -P)"
RUN_NAME="bug-generator-flow-gpt-oss-20b-solver"
RUN_DIR=$RLLM_DIR/runs/$RUN_NAME
mkdir -p "$RUN_DIR"

export WANDB_PROJECT="rllm-agent"
export WANDB_NAME=$RUN_NAME
export WANDB_DIR=$RUN_DIR

NUM_GPUS=8

# ------------------------------
# Static solver: gpt-oss-20b via OpenAI-compatible API (vLLM)
# ------------------------------
# This training script ASSUMES you have a vLLM server running elsewhere (recommended), e.g.:
#
#   # in a separate job/node (recommended so it doesn't fight this job for GPUs)
#   vllm serve "<HF_OR_LOCAL_PATH_TO_GPT_OSS_20B>" \
#     --host 0.0.0.0 \
#     --port 30001 \
#     --served-model-name "gpt-oss-20b" \
#     --dtype bfloat16 \
#     --gpu-memory-utilization 0.90 \
#     --max-model-len 16384
#
# Then point this job at it:
SOLVER_MODEL_NAME=${SOLVER_MODEL_NAME:-gpt-oss-20b}
SOLVER_BASE_URL=${SOLVER_BASE_URL:-http://localhost:30001/v1}

python3 -m examples.bugs.train_generator_flow \
    hydra.run.dir="$RUN_DIR" \
    +trainer.save_dir="$RLLM_DIR/checkpoints/" \
    rllm.workflow.workflow_args.solver_model="$SOLVER_MODEL_NAME" \
    rllm.workflow.workflow_args.solver_base_url="$SOLVER_BASE_URL" \
    rllm.workflow.workflow_args.solver_temperature=0.0 \
    rllm.workflow.workflow_args.solver_top_p=1.0 \
    rllm.stepwise_advantage.enable=True \
    rllm.stepwise_advantage.mode=per_step \
    rllm.stepwise_advantage.normalize_by_steps=True \
    rllm.workflow.use_workflow=True \
    rllm.workflow.n_parallel_tasks=128 \
    algorithm.adv_estimator=grpo \
    data.train_batch_size=64 \
    data.val_batch_size=256 \
    data.max_prompt_length=8192 \
    data.max_response_length=8192 \
    actor_rollout_ref.model.path=Qwen/Qwen3-4B \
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
    trainer.val_before_train=True \
    trainer.n_gpus_per_node=$NUM_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=40 \
    trainer.test_freq=20 \
    trainer.default_hdfs_dir=null \
    trainer.total_epochs=10

LOGDIR=$(ls -td /tmp/$USER/ray_*/session_*/logs 2>/dev/null | head -n1)
if [ -n "$LOGDIR" ]; then
    grep -nE "Traceback|ImportError|ModuleNotFoundError|OOM|CUDA" "$LOGDIR"/worker*.log | tail -n 60
    grep -nE "Traceback|ImportError|ModuleNotFoundError" "$LOGDIR"/python-core-worker*.log | tail -n 60
fi
