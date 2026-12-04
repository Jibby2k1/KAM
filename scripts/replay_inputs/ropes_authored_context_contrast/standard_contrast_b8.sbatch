#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:25:00
#SBATCH --array=0-6%2
#SBATCH --job-name=kam-ropes-contrast-b8
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
manifest=$2
inference=$(cd "$3" && pwd)
source_pin=$4
work=$(cd "$5" && pwd)
model=$(cd "$6" && pwd)
e314=/blue/uf-dsi/$USER/kam_e314_ropes_dev_20261202_v1/stage-v2

cd "$stage"
printf '%s  SOURCE.sha256\n' "$manifest" | sha256sum -c --quiet
sha256sum -c SOURCE.sha256 --quiet
(
    cd "$e314"
    printf '%s  E314_STAGE.sha256\n' e9d28d2465e7b536d996164bc5908e48a8ce7fcb60c09f9ff1bb2cffb75fd2fe | sha256sum -c --quiet
    sha256sum -c E314_STAGE.sha256 --quiet
)
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$stage:$e314:$e314/engine:$model:$model/runtime:$model/repo/scripts:$model/repo"
exec python -B "$stage/run_standard_contrast_b8.py" --work "$work" --inference "$inference" --source-pin "$source_pin" \
    --model-root "$model" --slot "$SLURM_ARRAY_TASK_ID"
