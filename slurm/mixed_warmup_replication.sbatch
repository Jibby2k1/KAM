#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --job-name=kam-bank-warmup
#SBATCH --output=logs/warmup-%A_%a.out
#SBATCH --error=logs/warmup-%A_%a.err

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_mixed_warmup_replication_dec01_v1"
cd "$stage"
module load pytorch/2.8.0
export PYTHONPATH="$stage:$stage/scripts"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
seeds=(1031903 1031921 1031927 1031947 1031959)
arms=(static-1 static-3 annealed-1 annealed-3 annealed-3-detached)
index="${SLURM_ARRAY_TASK_ID:?}"
exec python -B scripts/kam_mixed_warmup_replication.py run "$stage" --seed "${seeds[index / 5]}" --arm "${arms[index % 5]}"
