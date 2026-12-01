#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:03:00
#SBATCH --job-name=kam-gaussian-x86
#SBATCH --output=logs/fused-x86-%j.out
#SBATCH --error=logs/fused-x86-%j.err
set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_gaussian_fusion_crosscpu_dec01_v1"
cd "$stage"
module load pytorch/2.8.0
export CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
action="${1:-run}"
destination="$stage/outputs"
if [[ "$action" == smoke ]]; then
  destination="$stage/smoke"
fi
exec python -B scripts/replay_gaussian_fusion_crosscpu.py "$action" "$stage" --output "$destination"
