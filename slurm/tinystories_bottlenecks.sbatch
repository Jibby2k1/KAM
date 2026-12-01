#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:03:00
#SBATCH --job-name=kam-tinystories-bottlenecks
#SBATCH --output=logs/bottlenecks-%j.out
#SBATCH --error=logs/bottlenecks-%j.err

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_tinystories_bottlenecks_dec01_v1"
corpus="${KAM_TINYSTORIES_CORPUS:-/blue/uf-dsi/rvalle1/KAM_confirmation_v2_20260728/data/phase6_confirmation}"
cd "$stage"
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python -B scripts/profile_kam_tinystories_bottlenecks.py l4 "$stage" "$stage/historical" "$corpus"
