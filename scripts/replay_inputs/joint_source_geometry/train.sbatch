#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
phase="${2:?}"
native="${3:?}"
sha256sum --quiet -c TRAIN.sha256
(cd "$native" && sha256sum --quiet -c TRAIN.sha256)
module load pytorch/2.8.0
export PYTHONPATH="$native" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
seeds=(710831 710839 710857)
arms=(short affine query source)
i="${SLURM_ARRAY_TASK_ID:?}"
out=run
if [[ "$phase" == smoke ]]; then out=smoke; fi
exec python -B joint_train.py "$phase" "$native/tape" "$out" "${seeds[i%3]}" "${arms[i/3]}"
