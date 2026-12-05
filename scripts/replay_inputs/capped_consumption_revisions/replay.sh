#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
KAM_SOURCE="${1:?path to pinned source files}"
export KAM_OUTPUT="${2:?path to experiment output}"
export KAM_PYTHON="${KAM_PYTHON:-python3}"
export PYTHONPATH="${KAM_GDP_CODE:-../native_gdp_source_trust}:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -a 256 -c EXECUTION.sha256
mkdir -p "$KAM_OUTPUT/logs"
"$KAM_PYTHON" -BWerror prepare.py "$KAM_SOURCE" "$KAM_OUTPUT/tapes"
for stage in fit held; do
    for fold in 0 1 2 3; do
        for seed in 93911 93913 93923 93937 93949; do
            printf '%s %s %s\n' "$stage" "$fold" "$seed"
        done
    done | xargs -P "${KAM_CPUS:-5}" -n 3 sh -c '
      "$KAM_PYTHON" -BWerror train.py "$0" "$KAM_OUTPUT/tapes" "$KAM_OUTPUT/models" "$1" "$2" >"$KAM_OUTPUT/logs/$0-$1-$2.log" 2>&1
    '
    printf '%s complete in all 20 paired fold and seed runs.\n' "$stage"
done
