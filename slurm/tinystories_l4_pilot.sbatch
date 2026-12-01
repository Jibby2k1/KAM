#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:06:00
#SBATCH --array=0-2%2
#SBATCH --job-name=kam-tinystories-l4-pilot
#SBATCH --output=logs/l4-pilot-%A_%a.out
#SBATCH --error=logs/l4-pilot-%A_%a.err

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_tinystories_l4_pilot_dec01_v1"
corpus="${KAM_TINYSTORIES_CORPUS:-/blue/uf-dsi/rvalle1/KAM_confirmation_v2_20260728/data/phase6_confirmation}"
cd "$stage"
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
seeds=(118031 118057 118061)
idx="${SLURM_ARRAY_TASK_ID:?}"
exec python -B scripts/profile_kam_tinystories_l4_pilot.py l4 "$stage" "$stage/historical" "$corpus" --seed "${seeds[idx]}"
