#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c MODEL_INPUTS.sha256
sha256sum --quiet -c CROSS_INPUTS.sha256
module load pytorch/2.8.0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
seeds=(220517 220531 220549)
exec python -B crossover.py . "${seeds[SLURM_ARRAY_TASK_ID]}"
