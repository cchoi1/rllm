#!/bin/bash 
#SBATCH --partition=batch
#SBATCH --account=marlowe-m000123-pm04
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --mem=512GB
#SBATCH --cpus-per-task=100
#SBATCH --job-name="train_fixer_flow_with_generator_ckpt"
#SBATCH --output=train_fixer_flow_with_generator_ckpt.log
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

export RUN_NAME="kodcode-generator-fixer-qwen2.5-coder-7b-marlowe"
TIMESTAMP="$(date +"%Y-%m-%d_%H-%M-%S")"
RUN_DIR="/scratch/m000123/context_manager_caroline/rllm/runs/${RUN_NAME}_${TIMESTAMP}"
mkdir -p "$RUN_DIR"

export WANDB_PROJECT="rllm-agent"
export WANDB_NAME=$RUN_NAME
export WANDB_DIR=$RUN_DIR
# export WANDB_RESUME="must"
# export WANDB_RUN_ID="xif7p4op"

# =============================================================================
# Configuration
# =============================================================================

CHECKPOINT_DIR="/scratch/m000123/context_manager_caroline/rllm/checkpoints/rllm-agent/deepcoder-generator-solver-mixed/global_step_180"
mkdir -p "$CHECKPOINT_DIR"

# Server configuration
SERVER_MODEL="Qwen/Qwen2.5-Coder-7B-Instruct"
SERVER_PORT=30001
SERVER_GPUS="0,1"

# Training configuration
TRAIN_GPUS="2,3,4,5"
NUM_TRAIN_GPUS=4

# =============================================================================
# Step 1: Launch vLLM server on GPUs 0,1 (background)
# =============================================================================
echo "========================================"
echo "Launching vLLM server on GPUs $SERVER_GPUS"
echo "========================================"

CUDA_VISIBLE_DEVICES=$SERVER_GPUS vllm serve "$CHECKPOINT_DIR" \
    --host 0.0.0.0 \
    --port $SERVER_PORT \
    --served-model-name "$SERVER_MODEL" \
    --data-parallel-size 2 \
    > "$RUN_DIR/vllm_server.log" 2>&1 &

VLLM_PID=$!
echo "vLLM server started with PID: $VLLM_PID"

# =============================================================================
# Step 2: Wait for server to be ready
# =============================================================================
echo "Waiting for vLLM server to be ready..."
SERVER_URL="http://localhost:$SERVER_PORT/v1/models"
MAX_RETRIES=120  # 10 minutes max wait
RETRY_INTERVAL=5

for i in $(seq 1 $MAX_RETRIES); do
    if curl -s --max-time 5 "$SERVER_URL" > /dev/null 2>&1; then
        echo "✓ vLLM server is ready after $((i * RETRY_INTERVAL)) seconds"
        break
    fi
    
    # Check if vLLM process is still running
    if ! kill -0 $VLLM_PID 2>/dev/null; then
        echo "ERROR: vLLM server process died. Check $RUN_DIR/vllm_server.log"
        cat "$RUN_DIR/vllm_server.log" | tail -50
        exit 1
    fi
    
    echo "  Attempt $i/$MAX_RETRIES: Server not ready yet, waiting ${RETRY_INTERVAL}s..."
    sleep $RETRY_INTERVAL
done

# Final check
if ! curl -s --max-time 5 "$SERVER_URL" > /dev/null 2>&1; then
    echo "ERROR: vLLM server failed to start within $((MAX_RETRIES * RETRY_INTERVAL)) seconds"
    echo "Server log tail:"
    cat "$RUN_DIR/vllm_server.log" | tail -50
    kill $VLLM_PID 2>/dev/null
    exit 1
fi

echo "vLLM server is running at http://localhost:$SERVER_PORT/v1"

# =============================================================================
# Step 3: Run training on GPUs 2,3,4,5
# =============================================================================
echo "========================================"
echo "Starting training on GPUs $TRAIN_GPUS"
echo "========================================"

# Set CUDA_VISIBLE_DEVICES for training
# This makes GPUs 2,3,4,5 appear as 0,1,2,3 to the training process
export CUDA_VISIBLE_DEVICES=$TRAIN_GPUS

python3 -m examples.bugs_refactor.train_fixer_flow \
    hydra.run.dir="$RUN_DIR" \
    +trainer.save_dir="$HOME/rllm/checkpoints/" \
    rllm.workflow.use_workflow=True \
    rllm.workflow.n_parallel_tasks=128 \
    ++rllm.workflow.workflow_args.dataset_name="bigcodebench" \
    ++rllm.workflow.workflow_args.train_split="train" \
    +rllm.workflow.workflow_args.val_datasets='[bugbench:test,bugbench_qwen7b_sampled:test]' \
    ++rllm.workflow.workflow_args.synthesizer_model="$SERVER_MODEL" \
    ++rllm.workflow.workflow_args.synthesizer_base_url="http://localhost:$SERVER_PORT/v1" \
    ++rllm.workflow.workflow_args.synthesizer_temperature=0.6 \
    ++rllm.workflow.workflow_args.synthesizer_top_p=0.95 \
    +rllm.workflow.workflow_args.only_train_on_failures=True \
    +rllm.workflow.workflow_args.reward_pm1=False \
    +rllm.workflow.workflow_args.include_failed_test_output=True \
    +rllm.workflow.workflow_args.max_failed_test_output_chars=2000 \
    rllm.stepwise_advantage.enable=True \
    rllm.stepwise_advantage.mode=per_step \
    rllm.stepwise_advantage.normalize_by_steps=True \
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
    trainer.n_gpus_per_node=$NUM_TRAIN_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=5 \
    trainer.test_freq=5 \
    trainer.default_hdfs_dir=null \
    trainer.total_epochs=10

TRAIN_EXIT_CODE=$?

# =============================================================================
# Cleanup: Kill vLLM server
# =============================================================================
echo "========================================"
echo "Cleaning up..."
echo "========================================"

if kill -0 $VLLM_PID 2>/dev/null; then
    echo "Stopping vLLM server (PID: $VLLM_PID)..."
    kill $VLLM_PID
    wait $VLLM_PID 2>/dev/null
fi

# Check Ray logs for errors
LOGDIR=$(ls -td /tmp/$USER/ray_*/session_*/logs 2>/dev/null | head -n1)
if [ -n "$LOGDIR" ]; then
    echo "Checking Ray logs for errors..."
    grep -nE "Traceback|ImportError|ModuleNotFoundError|OOM|CUDA" "$LOGDIR"/worker*.log 2>/dev/null | tail -n 60
    grep -nE "Traceback|ImportError|ModuleNotFoundError" "$LOGDIR"/python-core-worker*.log 2>/dev/null | tail -n 60
fi

echo "========================================"
echo "Training completed with exit code: $TRAIN_EXIT_CODE"
echo "========================================"

exit $TRAIN_EXIT_CODE