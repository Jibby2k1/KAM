#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c CAPTURE.sha256
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
if [[ "${2:?}" == smoke ]]; then
  exec "$python" -B capture.py . validation --smoke
fi
roles=(train validation test book fr)
exec "$python" -B capture.py . "${roles[SLURM_ARRAY_TASK_ID]}"
