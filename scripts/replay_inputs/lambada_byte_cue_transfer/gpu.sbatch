#!/usr/bin/env bash
set -euo pipefail
umask 077
stage="${1:?}"
cd "$stage"
sha256sum --quiet -c GPU.sha256
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
history=/blue/uf-dsi/rvalle1/kam_tinystories_recurrent_score_v1.sIQ7xG7J
local_context=/blue/uf-dsi/rvalle1/kam_tinystories_local_context_v1.6OtRXPOO
export PYTHONPATH="$history:$local_context"
seeds=(741211 741223 741239)
exec python -B score.py "$stage" "$history" "${seeds[${SLURM_ARRAY_TASK_ID:?}]}"
