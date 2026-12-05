#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c CONDITIONED.sha256
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
p="${3:?}"
export PYTHONPATH="$p:${4:?}"
seeds=(661337 661343 661361 661373 661387)
i="${SLURM_ARRAY_TASK_ID:-0}"
exec python -BWerror conditioned.py "${2:?}" "$PWD/rows" "$p/rows" "${seeds[$i]}"
