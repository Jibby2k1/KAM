#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
phase="${2:?}"
native="${3:?}"
signed="${4:?}"
transfer="${5:?}"
sha256sum --quiet -c TRAIN.sha256
sha256sum --quiet -c EVAL.sha256
(cd "$native" && sha256sum --quiet -c TRAIN.sha256)
module load pytorch/2.8.0
export PYTHONPATH="$native" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ "$phase" == seal ]]; then
  exec python -B qualified.py "$native" "$signed" "$transfer" "$1"
fi
seeds=(710831 710839 710857)
arms=(short affine query source)
i="${SLURM_ARRAY_TASK_ID:?}"
exec python -B joint_eval.py "$native" "$signed" "$transfer" "$1" "${seeds[i%3]}" "${arms[i/3]}"
