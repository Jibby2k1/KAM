#!/usr/bin/env bash
set -euo pipefail
umask 077
prior=${1:?}
previous=${2:?}
learned=${3:?}
cd "${4:?}"
sha256sum --quiet -c STAGE.sha256
export PYTHONPATH="$prior:$previous:$learned"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
case "${5:?}" in
  prep_web) exec "$python" -B web_tape.py "$prior" "$previous" "$learned" . ;;
  prep_temporal) sha256sum --quiet -c temporal/RAW.sha256
                 exec "$python" -B temporal_tape.py "$prior" "$previous" "$learned" . temporal ;;
  smoke) exec "$python" -B capture_complement.py "$prior" "$previous" "$learned" . validation --smoke ;;
  inputs) roles=(train validation)
          exec "$python" -B capture_complement.py "$prior" "$previous" "$learned" . "${roles[SLURM_ARRAY_TASK_ID]}" ;;
  *) exec "$python" -B capture_complement.py "$prior" "$previous" "$learned" . "$5" ;;
esac
