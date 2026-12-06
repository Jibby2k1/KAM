#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c PREP.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
"$python" -B native_tape.py
"$python" -B native_tape.py "${2:?}" tape
