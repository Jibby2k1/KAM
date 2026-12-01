#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:08:00
#SBATCH --job-name=kam-expert-localize
#SBATCH --output=logs/localize-%j.out
#SBATCH --error=logs/localize-%j.err

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_expert_path_localization_dec01_v1"
cd "$stage"
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$stage:$stage/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
runner=scripts/audit_kam_expert_path_localization.py
python -B "$runner" fixture "$stage" --device cuda
for arm in advanced advanced_repeat index_select scatter_mm; do
  python -B "$runner" fit "$stage" --arm "$arm"
done
exec python -B "$runner" diagnose "$stage"
