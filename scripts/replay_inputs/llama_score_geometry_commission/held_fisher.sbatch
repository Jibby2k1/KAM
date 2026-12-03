#!/bin/bash
set -euo pipefail
umask 077
stage=$1
source_pin=$(python3 -c 'import json,sys; a=json.load(open(sys.argv[1])); assert a["rows"]==48 and a["width"]==256 and not a["uses_outcome_labels"];print(a["keyless_sha256"])' "$stage/fisher-held.safe.json")
args=(--token-pack "$stage/fisher-held.private.json" --pin "$source_pin"
      --out "$stage/held-fisher.safe.json" --layer 16 --width 3)
exec bash "$stage/native_trial.sbatch" "$stage" native_fisher "${args[@]}"
