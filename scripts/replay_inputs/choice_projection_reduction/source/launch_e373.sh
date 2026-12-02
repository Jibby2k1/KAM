#!/usr/bin/env bash
set -euo pipefail
umask 077
if (( $# != 7 )); then
  printf 'Usage: launch_e373.sh DEVICE STAGE MANIFEST_SHA E314_STAGE MODEL_ROOT FIXTURE_SHA OUTPUT\n' >&2
  exit 2
fi
device=$1
stage=$(cd "$2" && pwd)
manifest=$3
baseline=$(cd "$4" && pwd)
model=$(cd "$5" && pwd)
fixture=$6
output=$7
cd "$stage"
printf '%s  E373_STAGE.sha256\n' "$manifest" | sha256sum -c --quiet
sha256sum -c --quiet E373_STAGE.sha256
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec timeout --signal=TERM --kill-after=5s 480s python -B run_e373.py --e314-stage "$baseline" --model-root "$model" \
  --device "$device" --fixture-sha256 "$fixture" --output "$output"
