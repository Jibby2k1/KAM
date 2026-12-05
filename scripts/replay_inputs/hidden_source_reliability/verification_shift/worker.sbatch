#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c SOURCE.sha256
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
parent="${2:?}"
export PYTHONPATH="$parent"
seeds=(661337 661343 661361 661373 661387)
seed="${seeds[${SLURM_ARRAY_TASK_ID:?}]}"
exec python -BWerror stress.py "$parent/rows" "$seed" "$seed.safe.json"
