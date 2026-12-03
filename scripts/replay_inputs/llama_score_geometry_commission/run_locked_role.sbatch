#!/bin/bash
set -euo pipefail
umask 077
stage=$1
phase=$2
source_root=$3
role=$4
result=$5
shift 5
case "$phase:$role" in
    natural_trial:development|natural_trial:held|build_fit_tape:development|build_fit_tape:fit|build_fit_tape:held)
        ;;
    *) exit 2 ;;
esac
source_path="$source_root/$role.private.json"
read -r source_pin _ < <(sha256sum "$source_path")
test -n "$source_pin"
if [[ -f "$source_root/qualification.safe.json" ]]; then
    verify='import json,sys; r=json.load(open(sys.argv[1])); assert r["qualified"] is True and r["counts"][sys.argv[2]]["qualified"]>0'
    python3 -c "$verify" "$source_root/qualification.safe.json" "$role"
fi
native=(bash "$stage/native_trial.sbatch" "$stage" "$phase" --source "$source_path"
        --pin "$source_pin" --role "$role" --out "$result")
exec "${native[@]}" "$@"
