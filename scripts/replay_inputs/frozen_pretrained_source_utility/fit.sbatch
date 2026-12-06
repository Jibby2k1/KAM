#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c FIT.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
if [[ "${2:?}" == mass ]]; then
  exec "$python" -B fit.py . mass
fi
seeds=(220517 220531 220549)
exec "$python" -B fit.py . fit "${seeds[SLURM_ARRAY_TASK_ID]}"
