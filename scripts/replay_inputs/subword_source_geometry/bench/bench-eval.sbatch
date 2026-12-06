#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
model="${2:?}"
phase="${3:?}"
sha256sum --quiet -c BENCH_INPUTS.sha256
sha256sum --quiet -c BENCH_SCORE.sha256
(cd "$model" && sha256sum --quiet -c MODEL_INPUTS.sha256)
module load pytorch/2.8.0
export PYTHONPATH="$model" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ "$phase" == seal ]]; then
  exec python -B bench_eval.py seal "$model" .
fi
seeds=(220517 220531 220549)
arms=(short wide affine query source)
i="${SLURM_ARRAY_TASK_ID:?}"
exec python -B bench_eval.py test "$model" . "${seeds[i%3]}" "${arms[i/3]}"
