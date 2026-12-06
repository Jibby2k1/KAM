#!/usr/bin/env bash
set -euo pipefail
umask 077
prior=${1:?}
previous=${2:?}
cd "${3:?}"
sha256sum --quiet -c STAGE.sha256
export PYTHONPATH="$prior:$previous"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=3 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
case "${4:?}" in
  web_prep) exec "$python" -B web_tape.py "$prior" "$previous" . ;;
  temporal_prep) sha256sum --quiet -c temporal/RAW.sha256
                 exec "$python" -B temporal_tape.py "$prior" "$previous" . temporal ;;
  smoke) exec "$python" -B learn_capture.py "$prior" "$previous" . validation --smoke ;;
  inputs) roles=(train validation)
          exec "$python" -B learn_capture.py "$prior" "$previous" . "${roles[SLURM_ARRAY_TASK_ID]}" ;;
  *) exec "$python" -B learn_capture.py "$prior" "$previous" . "$4" ;;
esac
