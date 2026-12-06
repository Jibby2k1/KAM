#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
phase="${2:?}"
joint="${3:?}"
native="${4:?}"
sha256sum --quiet -c INPUTS.sha256
sha256sum --quiet -c SCORER.sha256
(cd "$joint" && sha256sum --quiet -c TRAIN.sha256 && sha256sum --quiet -c EVAL.sha256)
export PYTHONPATH="$joint:$native" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ "$phase" != eval ]]; then
  exec /blue/uf-dsi/rvalle1/venvs/kam/bin/python -B confirm.py "$phase" "$1" "$joint" "$native"
fi
module load pytorch/2.8.0
seeds=(710831 710839 710857)
arms=(short affine query source)
i="${SLURM_ARRAY_TASK_ID:?}"
exec python -B confirm.py eval "$1" "$joint" "$native" "${seeds[i%3]}" "${arms[i/3]}"
