#!/usr/bin/env bash
set -euo pipefail
umask 077
stage="${1:?}"
cd "$stage"
sha256sum --quiet -c SOURCE.sha256
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
history=/blue/uf-dsi/rvalle1/kam_tinystories_recurrent_score_v1.sIQ7xG7J
corpus=/blue/uf-dsi/rvalle1/KAM_confirmation_v2_20260728/data/phase6_confirmation
export PYTHONPATH="$history"
exec python -B source.py openai-test.jsonl "$corpus" "$history" "$stage"
