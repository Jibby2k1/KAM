#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c INPUTS.sha256
sha256sum --quiet -c SCORE.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
if [[ "${2:?}" == seal ]]; then
  exec "$python" -B seal.py features "$3" run
fi
seeds=(942661 942673 942707)
exec "$python" -B evaluate.py features run "${3:?}" "${4:?}" "${5:?}/tape" new_tape "${seeds[SLURM_ARRAY_TASK_ID]}"
