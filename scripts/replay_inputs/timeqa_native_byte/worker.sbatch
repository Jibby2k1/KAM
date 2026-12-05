#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
phase="${2:?}"
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum --quiet -c FIT_INPUTS.sha256
if [[ "$phase" == held ]]; then
  sha256sum --quiet -c HELD_INPUTS.sha256
fi
seeds=(881431 881449 881461)
python -B native.py "$phase" . "${seeds[${SLURM_ARRAY_TASK_ID:?}]}"
