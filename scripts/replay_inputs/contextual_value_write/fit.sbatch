#!/usr/bin/env bash
set -euo pipefail
umask 077
original=${1:?}
cd "${2:?}"
sha256sum --quiet -c STAGE.sha256
sha256sum --quiet -c FIT.sha256
export PYTHONPATH="$original"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
seeds=(220517 220531 220549)
exec /blue/uf-dsi/rvalle1/venvs/kam/bin/python -B state_fit.py . "${seeds[SLURM_ARRAY_TASK_ID]}"
