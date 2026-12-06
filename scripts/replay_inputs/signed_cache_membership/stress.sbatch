#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c STRESS.sha256
sha256sum --quiet -c SCORE.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec /blue/uf-dsi/rvalle1/venvs/kam/bin/python -B paired_stress.py features run "${2:?}" run/paired-stress.json
