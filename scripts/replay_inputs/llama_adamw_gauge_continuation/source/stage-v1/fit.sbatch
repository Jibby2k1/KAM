#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --job-name=kam-e160-gauge-fit
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --array=0-2
set -euo pipefail
umask 077
stage=$1
model=$2
parent=$3
data=$4
work=$5
cd "$stage"
sha256sum -c SHA256SUMS
test ! -e "$data/held.npy"
test ! -e "$data/retention.npy"
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$stage:$stage/source_repo:$stage/source_repo/scripts:$model/runtime"
seeds=(731201 731211 731221)
exec python -B runner.py fit --model "$model" --parent "$parent" --data "$data" --work "$work" \
  --seed "${seeds[SLURM_ARRAY_TASK_ID]}" --job-id "${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
