#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c SOURCE.sha256
sha256sum --quiet -c ANALYSIS.sha256
sha256sum --quiet -c SCORE.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
if [[ "${3:?}" == seal ]]; then
    exec "$python" -B seal.py features "$2" run
fi
seeds=(942661 942673 942707)
exec "$python" -B held.py features "$2" run "${seeds[SLURM_ARRAY_TASK_ID]}"
