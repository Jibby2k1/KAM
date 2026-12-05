#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c SOURCE.sha256
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
seeds=(83113 83117 83131 83137 83143)
i="${SLURM_ARRAY_TASK_ID:-0}"
exec python -BWerror run.py "${2:?}" "$PWD/rows" "${seeds[$i]}"
