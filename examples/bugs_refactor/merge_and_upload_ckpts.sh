source /scratch/m000123/miniconda3/etc/profile.d/conda.sh
conda activate /scratch/m000123/envs/rllm2

set -a
source ~/rllm/.env
set +a

python merge_and_upload_ckpts.py --jobs runs_to_upload.jsonl
