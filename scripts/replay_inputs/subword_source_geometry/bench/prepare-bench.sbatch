#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
model="${2:?}"
sha256sum --quiet -c BENCH_INPUTS.sha256
export PYTHONPATH="$model" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2
exec /blue/uf-dsi/rvalle1/venvs/kam/bin/python -B bench_prepare.py . "$model"
