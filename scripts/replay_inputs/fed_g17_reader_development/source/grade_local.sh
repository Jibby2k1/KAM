#!/usr/bin/env bash
set -euo pipefail
umask 077
role=${1:?dev or held role}
run=${2:?exact role score-run directory}
source=${3:?exact role source receipt}
source_sha=${4:?source receipt SHA-256}
gold=${5:?private role scorer map}
decision=${6:?new aggregate output path}
shift 6
[[ "$role" == dev && "$#" == 0 || "$role" == held && "$#" == 2 ]]
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin=${E197_PYTHON:-python3}
seal=$("$python_bin" -B -c '
import json, pathlib, re, sys
terminal=json.loads((pathlib.Path(sys.argv[1])/"terminal.json").read_text())
nonce=terminal.get("score_seal_sha256","")
if terminal.get("status")!="sealed-complete" or terminal.get("role")!=sys.argv[2] or not re.fullmatch("[0-9a-f]{64}",nonce):
    raise SystemExit("E197 role did not complete. Scorer map remains closed.")
print(nonce)
' "$run" "$role")
args=(--role "$role" --run "$run" --source "$source" --source-sha "$source_sha"
      --seal "$seal" --gold "$gold" --output "$decision")
if [[ "$role" == held ]]; then
    args+=(--dev-decision "$1" --dev-sha "$2")
fi
exec "$python_bin" -B "$root/grade.py" "${args[@]}"
