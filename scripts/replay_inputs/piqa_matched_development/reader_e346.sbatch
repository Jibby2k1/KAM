#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:20:00
#SBATCH --array=0-6%2
#SBATCH --job-name=kam-piqa-e346-reader
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
manifest=$2
parent=$(cd "$3" && pwd)
engine=$(cd "$4" && pwd)
model=$(cd "$5" && pwd)
inference=$(cd "$6" && pwd)
receipt=$7
work=$(cd "$8" && pwd)
cd "$stage"
printf '%s  E346_READER.sha256\n' "$manifest" | sha256sum -c --quiet
sha256sum -c --quiet E346_READER.sha256
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$engine/engine:$model:$model/runtime:$model/repo/scripts:$model/repo"
exec python -B read_e346.py --e334-site "$parent" --e314-stage "$engine" --inference "$inference" \
   --reader-receipt-sha256 "$receipt" --model-root "$model" --work "$work" --slot "$SLURM_ARRAY_TASK_ID"
