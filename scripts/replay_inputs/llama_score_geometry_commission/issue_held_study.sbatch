#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
source=$2
mode=$3
index=${SLURM_ARRAY_TASK_ID:?Missing Slurm array index}
[[ $index =~ ^([0-9]|1[01])$ ]]
start=$((8 * index))
stop=$((start + 8))
source_path="$source/held.private.json"
selection="$stage/sealed/selection.safe.json"
(cd "$stage/sealed"; sha256sum -c --quiet selection.sha256)
read -r selection_pin _ < <(sha256sum "$selection")
read -r source_pin _ < <(sha256sum "$source_path")
python3 - "$selection" "$source_pin" <<'PY'
import json
import sys

with open(sys.argv[1]) as handle:
    selection = json.load(handle)
assert selection["held_source_pin"] == sys.argv[2]
PY

case "$mode" in
    fit)
        path="$stage/held-fit-$index.private.npz"
        [[ ! -e $path ]]
        exec bash "$stage/run_locked_role.sbatch" "$stage" build_fit_tape "$source" held "$path" \
            --start "$start" --stop "$stop" --selection "$selection" --selection-pin "$selection_pin"
        ;;
    natural)
        receipt="$stage/held-natural-$index.safe.json"
        trace="$stage/held-natural-$index.private.json"
        [[ ! -e $receipt && ! -e $trace ]]
        exec bash "$stage/run_locked_role.sbatch" "$stage" natural_trial "$source" held "$receipt" \
            --start "$start" --stop "$stop" --amplitude .25 --finite-cap 2 --max-answer 16 --private-trace "$trace"
        ;;
    *) exit 2 ;;
esac
