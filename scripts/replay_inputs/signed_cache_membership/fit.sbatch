#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c ANALYSIS.sha256
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
seeds=(942661 942673 942707)
exec "$python" -B signed.py "${2:?}" run "${seeds[SLURM_ARRAY_TASK_ID]}"
