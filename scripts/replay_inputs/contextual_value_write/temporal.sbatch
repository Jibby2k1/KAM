#!/usr/bin/env bash
set -euo pipefail
umask 077
original=${1:?}
cd "${2:?}"
sha256sum --quiet -c TEMPORAL.sha256
sha256sum --quiet -c STAGE.sha256
export PYTHONPATH="$original"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
case "${3:?}" in
  prep) sha256sum --quiet -c temporal/RAW.sha256
        exec "$python" -B temporal_build.py "$original" . temporal ;;
  capture) exec "$python" -B state_capture.py "$original" temporal fresh ;;
  score) sha256sum --quiet -c SCORE.sha256
         exec "$python" -B temporal_score.py . temporal ;;
  *) exit 2 ;;
esac
