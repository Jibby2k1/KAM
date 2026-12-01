#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=14G
#SBATCH --time=00:28:00

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_modular_exposure_dec01_v1"
cd "$stage"
module load pytorch/2.8.0
export PYTHONPATH="$stage"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python -B kam_modular_addition_exposure.py run "$stage" --index "${SLURM_ARRAY_TASK_ID:?}"
