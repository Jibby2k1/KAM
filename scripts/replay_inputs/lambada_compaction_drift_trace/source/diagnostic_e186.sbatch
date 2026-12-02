#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --job-name=kam-e186-compact-diag
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:12:00
set -euo pipefail
umask 077
if (( $# != 4 )); then
    printf 'Required arguments are stage, model root, protocol SHA-256 and CPU fixture SHA-256.\n' >&2
    exit 2
fi
stage=$1
model=$2
protocol=$3
fixture=$4
cd "$stage"
sha256sum -c STAGE.sha256 --quiet
sha256sum -c INHERITED_E182.sha256 --quiet
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage:$model:$model/runtime:$model/repo/scripts:$model/repo"
exec python -B diagnose.py --model-root "$model" --work "$stage/run-${SLURM_JOB_ID:?}" --protocol "$protocol" --fixture "$fixture"
