#!/usr/bin/env bash
set -euo pipefail
umask 077
stage="${1:?}"
tape="${2:?}"
cd "$stage"
sha256sum --quiet -c SOURCE.sha256
sha256sum --quiet -c HISTORY.sha256
sha256sum --quiet -c TAPE.sha256
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
seeds=(881431 881449 881461)
i="${SLURM_ARRAY_TASK_ID:?}"
exec python -B history.py "$tape" "$stage/rows" "${seeds[i]}"
