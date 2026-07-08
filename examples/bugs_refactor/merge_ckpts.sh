source /scratch/m000123/miniconda3/etc/profile.d/conda.sh
conda activate /scratch/m000123/envs/rllm2
set -a
source ~/rllm/.env
set +a

# export CKPT_ROOT=~/rllm/checkpoints/rllm-agent/1-20-large-bcb-generator-fixer-qwen2.5-coder-7b-marlowe-v3
# export OUT_ROOT=~/rllm/checkpoints/rllm-agent/1-20-large-bcb-generator-fixer-qwen2.5-coder-7b-marlowe-v3-merged
# export CKPT_ROOT=~/rllm/checkpoints/rllm-agent/large-bcb-target-frozen-generator-fixer-qwen2.5-coder-7b-marlowe
# export OUT_ROOT=~/rllm/checkpoints/rllm-agent/large-bcb-target-frozen-generator-fixer-qwen2.5-coder-7b-marlowe-merged
# export CKPT_ROOT=~/rllm/checkpoints/rllm-agent/500_all_embed_diff_bcb-marlowe
# export OUT_ROOT=~/rllm/checkpoints/rllm-agent/500_all_embed_diff_bcb-marlowe-merged
# export CKPT_ROOT=~/rllm/checkpoints/rllm-agent/200_all_embed_diff_bcb-marlowe
# export OUT_ROOT=~/rllm/checkpoints/rllm-agent/200_all_embed_diff_bcb-marlowe-merged
# export CKPT_ROOT=~/rllm/checkpoints/rllm-agent/10_all_embed_diff_bcb-marlowe
# export OUT_ROOT=~/rllm/checkpoints/rllm-agent/10_all_embed_diff_bcb-marlowe-merged
# export CKPT_ROOT=~/rllm/checkpoints/rllm-agent/1-20-large-embed-diff-bcb-generator-fixer-qwen2.5-coder-7b-marlowe
# export OUT_ROOT=~/rllm/checkpoints/rllm-agent/1-20-large-embed-diff-bcb-generator-fixer-qwen2.5-coder-7b-marlowe-merged
# export CKPT_ROOT=~/rllm/checkpoints/rllm-agent/large-bcb-target-frozen-generator-fixer-qwen2.5-coder-7b-marlowe
# export OUT_ROOT=~/rllm/checkpoints/rllm-agent/large-bcb-target-frozen-generator-fixer-qwen2.5-coder-7b-marlowe-merged
# export CKPT_ROOT=~/rllm/checkpoints/rllm-agent/1-20-large-embed-diff-mix-bcb-generator-fixer-qwen2.5-coder-7b-marlowe
# export OUT_ROOT=~/rllm/checkpoints/rllm-agent/1-20-large-embed-diff-mix-bcb-generator-fixer-qwen2.5-coder-7b-marlowe-merged
# export CKPT_ROOT=~/rllm/checkpoints/rllm-agent/1-20-large-mix-bcb-generator-fixer-marlowe
# export OUT_ROOT=~/rllm/checkpoints/rllm-agent/1-20-large-mix-bcb-generator-fixer-marlowe-merged
# export CKPT_ROOT=~/rllm/checkpoints/rllm-agent/large-embed-diff-qwen7b-target-bcb-generator-fixer-qwen2.5-coder-7b-marlowe
# export OUT_ROOT=~/rllm/checkpoints/rllm-agent/large-embed-diff-qwen7b-target-bcb-generator-fixer-qwen2.5-coder-7b-marlowe-merged
# export CKPT_ROOT=~/rllm/checkpoints/rllm-agent/1-17-mix-embed-diff-bcb-generator-fixer-qwen2.5-coder-7b-marlowe
# export OUT_ROOT=~/rllm/checkpoints/rllm-agent/1-17-mix-embed-diff-bcb-generator-fixer-qwen2.5-coder-7b-marlowe-merged
export CKPT_ROOT=~/rllm/checkpoints/rllm-agent/1-20-large-embed-diff-mix-model-bcb-generator-fixer-qwen2.5-coder-7b-marlowe
export OUT_ROOT=~/rllm/checkpoints/rllm-agent/1-20-large-embed-diff-mix-model-bcb-generator-fixer-qwen2.5-coder-7b-marlowe-merged
# export CKPT_ROOT=~/rllm/checkpoints/rllm-agent/small-bb-embed-diff-mix-bcb-generator-fixer-qwen2.5-coder-7b-marlowe
# export OUT_ROOT=~/rllm/checkpoints/rllm-agent/small-bb-embed-diff-mix-bcb-generator-fixer-qwen2.5-coder-7b-marlowe-merged

mkdir -p "$OUT_ROOT"

for stepdir in "$CKPT_ROOT"/global_step_*; do
  step=$(basename "$stepdir")
  in_actor="$stepdir/actor"
  out_dir="$OUT_ROOT/$step/actor_merged"

  # skip if already merged
  if [ -f "$out_dir/config.json" ]; then
    echo "[skip] $step already merged -> $out_dir"
    continue
  fi

  mkdir -p "$out_dir"

  echo "[merge] $step: $in_actor -> $out_dir"
  python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir "$in_actor" \
    --target_dir "$out_dir"
done

ls "$OUT_ROOT" | head
ls "$OUT_ROOT/global_step_10/actor_merged" | head
test -f "$OUT_ROOT/global_step_10/actor_merged/config.json" && echo "✅ merged looks HF-like"

