#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:12:00
#SBATCH --job-name=kam-router-margin
#SBATCH --output=logs/router-margin-%A_%a.out
#SBATCH --error=logs/router-margin-%A_%a.err

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_expert_margin_training_dec01_v1"
cd "$stage"
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$stage:$stage/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
runner=scripts/kam_expert_margin_training.py
phase="${1:?Supply screen, calibrate, test, or smoke}"
if [[ "$phase" == smoke ]]; then
  export CUDA_VISIBLE_DEVICES=""
  exec python -B "$runner" smoke "$stage"
fi
jobs=$(python -B "$runner" jobs "$stage" --phase "$phase" --task "${SLURM_ARRAY_TASK_ID:?}")
while read -r seed operator recipe; do
  python -B "$runner" fit "$stage" --phase "$phase" --seed "$seed" --operator "$operator" --recipe "$recipe"
done <<< "$jobs"
