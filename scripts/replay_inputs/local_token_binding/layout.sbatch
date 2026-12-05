#!/usr/bin/env bash
set -euo pipefail
umask 077
stage="${1:?}"
cd "$stage"
sha256sum --quiet -c SOURCE.sha256
sha256sum --quiet -c LAYOUT.sha256
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$stage"
seeds=(881431 881449 881461)
taps=(local delayed)
i="${SLURM_ARRAY_TASK_ID:?}"
exec python -B layout/layout_shift.py "$stage/rows" "${seeds[i%3]}" "${taps[i/3]}"
