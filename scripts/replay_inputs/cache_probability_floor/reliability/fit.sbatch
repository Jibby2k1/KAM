#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c FIT.sha256
export PYTHONPATH="${2:?}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
seeds=(942661 942673 942707)
exec /blue/uf-dsi/rvalle1/venvs/kam/bin/python -B fit_router.py "$2" "$3" "$4" "$1/run" "${seeds[SLURM_ARRAY_TASK_ID]}"
