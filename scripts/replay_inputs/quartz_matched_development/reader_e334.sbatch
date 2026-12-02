#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:20:00
#SBATCH --array=0-6%2
#SBATCH --job-name=kam-quartz-e334-reader
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
manifest=$2
baseline=$(cd "$3" && pwd)
model=$(cd "$4" && pwd)
inference=$(cd "$5" && pwd)
receipt=$6
work=$(cd "$7" && pwd)
cd "$stage"
printf '%s  E334_READER.sha256\n' "$manifest" | sha256sum -c --quiet
sha256sum -c --quiet E334_READER.sha256
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$baseline/engine:$model:$model/runtime:$model/repo/scripts:$model/repo"
exec python -B read_e334.py --e314-stage "$baseline" --inference "$inference" \
   --reader-receipt-sha256 "$receipt" --model-root "$model" --work "$work" --slot "$SLURM_ARRAY_TASK_ID"
