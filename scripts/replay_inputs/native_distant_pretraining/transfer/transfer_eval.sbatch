#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c TRANSFER.sha256
sha256sum --quiet -c TRANSFER_EVAL.sha256
export PYTHONPATH="${2:?}"
(cd "$PYTHONPATH" && sha256sum --quiet -c TRAIN.sha256 && sha256sum --quiet -c SCORE.sha256)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ "${3:?}" == "score" ]]; then
    module load pytorch/2.8.0
    exec python -B transfer_score.py tape "$PYTHONPATH" results "${SLURM_ARRAY_TASK_ID:?}"
fi
exec /blue/uf-dsi/rvalle1/venvs/kam/bin/python -B transfer_count.py tape "$PYTHONPATH" results
