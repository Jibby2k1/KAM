#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
phase="${2:?}"
sha256sum --quiet -c MODEL_INPUTS.sha256
sha256sum --quiet -c TRANSFER_INPUTS.sha256
sha256sum --quiet -c TRANSFER_SCORE.sha256
module load pytorch/2.8.0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ "$phase" == seal ]]; then
  exec python -B transfer_eval.py seal .
fi
seeds=(220517 220531 220549)
arms=(short wide affine query source)
i="${SLURM_ARRAY_TASK_ID:?}"
exec python -B transfer_eval.py test . "${seeds[i%3]}" "${arms[i/3]}"
