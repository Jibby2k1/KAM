#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c TRAIN.sha256
sha256sum --quiet -c CROSSOVER.sha256
module load pytorch/2.8.0
export PYTHONPATH="$2" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
seeds=(710831 710839 710857)
exec python -B crossover.py "$1" "$2" "$3" "$4" "${seeds[SLURM_ARRAY_TASK_ID]}"
