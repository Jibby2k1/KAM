#!/usr/bin/env bash
set -euo pipefail
umask 077
prior=${1:?}
cd "${2:?}"
sha256sum --quiet -c FLOOR.sha256
sha256sum --quiet -c TEACHER.sha256
export PYTHONPATH="$PWD:$prior"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
exec /blue/uf-dsi/rvalle1/venvs/kam/bin/python -B floor_write/diagnose.py "$prior" . floor_write/result.json
