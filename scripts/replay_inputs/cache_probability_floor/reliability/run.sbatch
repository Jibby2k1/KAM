#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${2:?}"
sha256sum --quiet -c FIT.sha256
sha256sum --quiet -c SCORE.sha256
export PYTHONPATH="${3:?}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
if [[ "${1:?}" == prepare ]]; then
  exec "$python" -B prepare_opened.py "$3" "$4" "$5" augmented
fi
exec "$python" -B score_router.py "$1" "$3" "$4" "$5" "$2"
