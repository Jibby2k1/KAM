#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c SOURCE_AND_CODE.sha256
sha256sum --quiet -c SCORE.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec /blue/uf-dsi/rvalle1/venvs/kam/bin/python -B seal_strong.py features run
