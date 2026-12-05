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
hist=/blue/uf-dsi/rvalle1/kam_tinystories_recurrent_score_v1.sIQ7xG7J
corpus=/blue/uf-dsi/rvalle1/KAM_confirmation_v2_20260728/data/phase6_confirmation
export PYTHONPATH="$hist"
if [[ "$role" == count ]] ; then
  exec python -B ngram.py "$corpus" "$hist" ngram.safe.json
fi
seeds=(741211 741223 741239)
seed="${seeds[${SLURM_ARRAY_TASK_ID:?}]}"
exec python -B truncate.py "$corpus" "$hist" "truncate-$seed.safe.json" "$seed"
