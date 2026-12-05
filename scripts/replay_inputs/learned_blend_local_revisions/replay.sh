#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
kam_source="${1:?pinned publisher files directory}"
export KAM_OUTPUT="${2:?output directory}"
export KAM_PYTHON="${KAM_PYTHON:-python3}"
export PYTHONPATH="${KAM_SOFT_CODE:-../soft_cap_federal_revisions}:${KAM_ADAPT_CODE:-../adaptive_residential_revisions}:${KAM_GDP_CODE:-../native_gdp_source_trust}:${KAM_CAP_CODE:-../capped_consumption_revisions}:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -a 256 -c EXECUTION.sha256
mkdir -p "$KAM_OUTPUT/logs"
"$KAM_PYTHON" -BWerror pack.py "$kam_source" "$KAM_OUTPUT/tapes"
phase() {
    for fold in 0 1 2 3; do
        for seed in 98621 98627 98639 98641 98663; do
            printf '%s %s %s\n' "$1" "$fold" "$seed"
        done
    done | xargs -P "${KAM_CPUS:-5}" -n 3 sh -c '
      "$KAM_PYTHON" -BWerror learned_train.py "$0" "$KAM_OUTPUT/tapes" "$KAM_OUTPUT/models" "$1" "$2" --selection "$KAM_OUTPUT/selection.json" >"$KAM_OUTPUT/logs/$0-$1-$2.log" 2>&1
    '
    printf '%s complete in all 20 paired runs.\n' "$1"
}
phase fit
phase dev
"$KAM_PYTHON" -BWerror score.py select "$KAM_OUTPUT"
phase test
"$KAM_PYTHON" -BWerror score.py report "$KAM_OUTPUT"
