#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:40:00
#SBATCH --array=0-5%2
#SBATCH --job-name=kam-tinystories-fresh
#SBATCH --output=logs/fresh-%A_%a.out
#SBATCH --error=logs/fresh-%A_%a.err

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_tinystories_10m_fresh_dec01_v1"
corpus="${KAM_TINYSTORIES_CORPUS:-/blue/uf-dsi/rvalle1/KAM_confirmation_v2_20260728/data/phase6_confirmation}"
cd "$stage"
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
seeds=(118081 118087 118093)
arms=(T-KAM-F T-WIDE)
i="${SLURM_ARRAY_TASK_ID:?}"
args=("$stage" --history "$stage/historical" --corpus "$corpus" --output "$stage/rows" --seed "${seeds[i/2]}" --arm "${arms[i%2]}")
python -B scripts/kam_tinystories_10m_fresh.py fit "${args[@]}"
exec python -B scripts/kam_tinystories_10m_fresh.py resume "${args[@]}"
