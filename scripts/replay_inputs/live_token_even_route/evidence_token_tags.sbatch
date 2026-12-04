#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
replicate=$2
[[ "$replicate" =~ ^[12]$ ]]
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256
out="$stage/run-$replicate"
mkdir -m 700 "$out"
chmod g-s "$out"

runtime=/blue/uf-dsi/$USER
base=/blue/bala1s/$USER
module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

exec python -B qualify_evidence_token_masks.py \
  --work "$base/kam_live_token_factorial_nov28_v1" \
  --tokenizer-dir "$base/kam_llama3_factorial_v1/model" \
  --publisher-parquet "$base/kam_long_hotpot_transfer_nov28_v1/hotpot-train-0.parquet" \
  --publisher-parquet "$stage/hotpot-train-1.parquet" --out "$out"
