#!/usr/bin/env bash
set -euo pipefail
umask 077
stage="${1:?}"
role="${2:?}"
cd "$stage"
sha256sum --quiet -c SOURCE.sha256
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
seeds=(881431 881449 881461)
regimes=(historical anchor iid_full)
if [[ "$role" == fixture_cuda ]]; then
  exec python -B raw_labels.py fixture_cuda "$stage/fixture" "${seeds[0]}" iid_full
fi
i="${SLURM_ARRAY_TASK_ID:?}"
exec python -B raw_labels.py "$role" "$stage/rows" "${seeds[i%3]}" "${regimes[i/3]}"
