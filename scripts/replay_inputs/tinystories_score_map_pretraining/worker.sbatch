#!/usr/bin/env bash
set -euo pipefail
umask 077
stage="${1:?}"
role="${2:?}"
cd "$stage"
sha256sum --quiet -c SOURCE.sha256
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
seeds=(741211 741223 741239)
corpus=/blue/uf-dsi/rvalle1/KAM_confirmation_v2_20260728/data/phase6_confirmation
if [[ "$role" == fixture ]]; then
  exec python -B run.py fixture "$corpus" "$stage/fixture" 741211
fi
exec python -B run.py "$role" "$corpus" "$stage/rows" "${seeds[${SLURM_ARRAY_TASK_ID:?}]}"
