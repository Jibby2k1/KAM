#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source_dir="${1:?pass the directory with the pinned publisher files}"
out="${2:?pass an output directory}"
export KAM_SPF_PYTHON="${KAM_SPF_PYTHON:-python3}"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$out/logs"
shasum -a 256 -c PRE_HELD.sha256
shasum -a 256 -c SENSITIVITY.sha256
"$KAM_SPF_PYTHON" -BWerror data.py "$source_dir" "$out/tapes"
"$KAM_SPF_PYTHON" -BWerror reference.py dev "$out/tapes" "$out/reference-dev.json"
"$KAM_SPF_PYTHON" -BWerror reference.py held "$out/tapes" "$out/reference-held.json" --seal "$out/reference-dev.json"
"$KAM_SPF_PYTHON" -BWerror empirical.py "$out/tapes" "$source_dir" "$out/empirical.json"
export KAM_SPF_OUTPUT="$out"
for stage in fit held; do
    for fold in 0 1 2 3; do
        for seed in 92731 92737 92753 92761 92767; do
            printf '%s %s %s\n' "$stage" "$fold" "$seed"
        done
    done | xargs -P "${KAM_SPF_CPUS:-4}" -n 3 sh -c '
        "$KAM_SPF_PYTHON" -BWerror learn.py "$0" "$KAM_SPF_OUTPUT/tapes" "$KAM_SPF_OUTPUT/models" "$1" "$2" >"$KAM_SPF_OUTPUT/logs/$0-$1-$2.txt" 2>&1
    '
done
"$KAM_SPF_PYTHON" -BWerror summarize.py "$out/tapes" "$out/models" "$out/summary.json" "$out/receipts.json"
"$KAM_SPF_PYTHON" -BWerror plot.py "$out/summary.json" "$out/empirical.json" "$out/real-revision-trust.png"
