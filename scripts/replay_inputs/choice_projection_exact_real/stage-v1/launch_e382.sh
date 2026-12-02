#!/usr/bin/env bash
set -euo pipefail
umask 077
device=$1
stage=$2
pin=$3
output=$4
cd "$stage"
printf '%s  E382_STAGE.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E382_STAGE.sha256
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
shared=/blue/uf-dsi/rvalle1
e373="$shared/kam_e373_choice_reduction_20261202_v1"
e314="$shared/kam_e314_ropes_dev_20261202_v1/stage-v2"
model=/blue/bala1s/rvalle1/kam_llama3_factorial_v1
exec timeout --signal=TERM --kill-after=5s 480s python -B run_e382.py --device "$device" --stage-sha256 "$pin" \
  --e373-stage "$e373/stage-v1" --e373-safe "$e373/$device-v1.safe.json" \
  --e314-stage "$e314" --model-root "$model" --output "$output"
