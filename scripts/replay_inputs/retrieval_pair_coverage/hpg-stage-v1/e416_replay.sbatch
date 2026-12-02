#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$1
device=$2
manifest=$3
cd "$root/hpg-stage-v1"
printf '%s  HPG_STAGE.sha256\n' "$manifest" | sha256sum -c --quiet
sha256sum -c --quiet HPG_STAGE.sha256
test "$(sha256sum "$root/source-v1/SOURCE_SHA256SUMS" | cut -d' ' -f1)" = de38f1e8c7ba3a25f29aa0d96fb9a58829939d67f3c7fca9adcff36c9b6f4ab5
cd "$root/source-v1"
sha256sum -c --quiet SOURCE_SHA256SUMS
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B run.py --device "$device" --out "$root/$device-v1"
sha=$(sha256sum "$root/$device-v1/aggregate.safe.json" | cut -d' ' -f1)
python -B audit.py "$root/$device-v1" "$sha" > "$root/$device-v1/audit.safe.json"
