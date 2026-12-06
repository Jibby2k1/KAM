#!/usr/bin/env bash
set -euo pipefail
umask 077
original=${1:?}
cd "${2:?}"
sha256sum --quiet -c STAGE.sha256
export PYTHONPATH="$original"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
case "${3:?}" in
  prep) exec "$python" -B fresh.py "$original" . ;;
  smoke) exec "$python" -B state_capture.py "$original" . validation --smoke ;;
  ordinary)
    roles=(train validation test book fr)
    exec "$python" -B state_capture.py "$original" . "${roles[SLURM_ARRAY_TASK_ID]}" ;;
  fresh) exec "$python" -B state_capture.py "$original" . fresh ;;
  *) exit 2 ;;
esac
