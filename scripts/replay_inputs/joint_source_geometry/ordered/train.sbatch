#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
phase="${2:?}"
native="${3:?}"
joint="${4:?}"
sha256sum --quiet -c TRAIN.sha256
(cd "$joint" && sha256sum --quiet -c TRAIN.sha256)
module load pytorch/2.8.0
export PYTHONPATH="$joint:$native" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
seeds=(710831 710839 710857)
arms=(mean recent control detached)
i="${SLURM_ARRAY_TASK_ID:?}"
out=run
if [[ "$phase" == smoke ]]; then out=smoke; fi
exec python -B order_train.py "$phase" "$native/tape" "$out" "${seeds[i%3]}" "${arms[i/3]}"
