#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c PREP.sha256
sha256sum --quiet -c TRAIN.sha256
sha256sum --quiet -c SCORE.sha256
sha256sum --quiet -c HELD.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
"$python" -B qualify_fit.py tape run
"$python" -B native_count.py held tape run
