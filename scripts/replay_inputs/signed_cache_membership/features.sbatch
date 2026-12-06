#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c SOURCE.sha256
sha256sum --quiet -c ANALYSIS.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec /blue/uf-dsi/rvalle1/venvs/kam/bin/python -B signed_features.py "${2:?}" tape features
