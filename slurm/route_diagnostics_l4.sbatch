#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:04:00
#SBATCH --job-name=kam-route-diag
#SBATCH --output=logs/diag-%j.out
#SBATCH --error=logs/diag-%j.err
set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_route_diagnostics_vectorized_dec01_v1"
cd "$stage"
sha256sum --check --quiet pins.sha256
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$stage"
exec python -B benchmark.py --device cuda --output l4-result.json
