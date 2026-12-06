#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
role="${2:?}"
sha256sum --quiet -c PREP.sha256
sha256sum --quiet -c TRAIN.sha256
module load pytorch/2.8.0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
seeds=(710831 710839 710857)
modes=(short wide local fixed affine product)
i="${SLURM_ARRAY_TASK_ID:?}"
out=run
if [[ "$role" == "smoke" ]]; then
    out=smoke
fi
exec python -B native_train.py "$role" tape "$out" "${seeds[i%3]}" "${modes[i/3]}"
