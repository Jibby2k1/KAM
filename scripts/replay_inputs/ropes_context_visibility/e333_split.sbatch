#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:18:00
#SBATCH --job-name=kam-ropes-e333-split
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
manifest=$2
baseline=$(cd "$3" && pwd)
prior=$(cd "$4" && pwd)
inference=$(cd "$5" && pwd)
old=$(cd "$6" && pwd)
work=$(cd "$7" && pwd)
model=$(cd "$8" && pwd)
cd "$stage"
printf '%s  E333_STAGE.sha256\n' "$manifest" | sha256sum -c --quiet
sha256sum -c E333_STAGE.sha256 --quiet
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$baseline/engine:$model:$model/runtime:$model/repo/scripts:$model/repo"
args=(--e314-stage "$baseline" --e324-stage "$prior" --e324-work "$old" --inference "$inference"
      --work "$work" --model-root "$model" --index "$SLURM_ARRAY_TASK_ID")
exec python -B run_e333.py "${args[@]}"
