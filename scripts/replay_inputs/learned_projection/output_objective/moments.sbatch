#!/usr/bin/env bash
set -euo pipefail
umask 077
prior=${1:?}
previous=${2:?}
cd "${3:?}"
sha256sum --quiet -c OBJECTIVE.sha256
export PYTHONPATH="$PWD:$prior:$previous"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
roles=(train validation)
exec /blue/uf-dsi/rvalle1/venvs/kam/bin/python -B output_objective/moments.py "$prior" "$previous" . "${roles[SLURM_ARRAY_TASK_ID]}"
