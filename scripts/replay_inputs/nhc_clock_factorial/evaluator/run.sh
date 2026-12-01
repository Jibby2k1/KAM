#!/bin/sh
# Run after acquiring one authorized RTX resource. This script never submits a job.
set -eu
umask 077
if [ "$#" -ne 7 ]; then
    printf '%s\n' "Usage: sh run.sh WORK PANEL E142_TRUTH_DIR ORACLE HELPER CUDA_LOADER MODEL" >&2
    exit 2
fi
work=$1
panel=$2
truth=$3
oracle=$4
helper=$5
loader=$6
model=$7
code=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
mkdir -m 700 "$work"
for phase in generated development test; do
    status=0
    if [ "$phase" != generated ]; then
        python -B "$code/evaluate.py" ready --phase "$phase" --work "$work" --panel "$panel" || status=$?
        case "$status" in
            0) ;;
            4) printf '%s\n' 'Stopped at the registered previous-stage gate.'; exit 0 ;;
            *) exit "$status" ;;
        esac
    fi
    python -B "$code/evaluate.py" score --phase "$phase" --work "$work" --panel "$panel" \
        --helper "$helper" --loader "$loader" --model "$model"
    if [ "$phase" = generated ]; then
        phase_truth="$panel/generated/truth.json"
    else
        phase_truth="$truth/$phase.json"
    fi
    python -B "$code/evaluate.py" grade --phase "$phase" --work "$work" --panel "$panel" \
        --truth "$phase_truth" --oracle "$oracle"
done
