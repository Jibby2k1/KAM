#!/bin/bash
set -euo pipefail
if [[ $# -ne 1 ]]; then
  echo 'Usage: bash replay.sh E187_PRIVATE_ARCHIVE' >&2
  exit 2
fi
work=$(cd -- "$(dirname -- "$0")" && pwd)
archive=$(cd -- "$1" && pwd)
python=${E194_PYTHON:-python3.11}
umask 077
scratch=$(mktemp -d)
trap 'rm -f -- "$scratch/intake-v1.json" "$scratch/intake-v2.json" "$scratch/v1-safe.json" "$scratch/v2-safe.json" "$scratch/result.json"; rmdir -- "$scratch"' EXIT
"$python" -B "$work/attempt-v1/verify_e194.py" --fixture >/dev/null
"$python" -B "$work/verify_e194.py" --fixture >/dev/null
"$python" -B "$work/attempt-v1/verify_e194.py" --archive "$archive" --lock "$scratch/intake-v1.json" > "$scratch/v1-safe.json"
cmp "$scratch/v1-safe.json" "$work/attempt-v1/intake-safe.json"
"$python" -B "$work/verify_e194.py" --archive "$archive" --lock "$scratch/intake-v2.json" > "$scratch/v2-safe.json"
cmp "$scratch/v2-safe.json" "$work/intake-safe-v2.json"
"$python" -B - "$scratch/intake-v1.json" "$scratch/intake-v2.json" <<'PY'
import json
from pathlib import Path
from sys import argv

first, repaired = (json.loads(Path(p).read_text()) for p in argv[1:])
fields = ('plan_sha256', 'exact_private_roster', 'exact_private_roster_sha256', 'edition_custody', 'heading_custody')
if not all(first[key] == repaired[key] for key in fields):
    raise SystemExit('Roster, address or native body changed across pregrade attempts')
PY
"$python" -B "$work/verify_e194.py" --archive "$archive" --lock "$scratch/intake-v2.json" \
  --lock-pin 3c25342a198b2b669320fe78d146e297d48615c7856a37705b6e327357f18950 \
  --output "$scratch/result.json"
cmp "$scratch/result.json" "$work/aggregate.json"
printf '%s\n' 'Both source gates and final aggregate replayed byte for byte.'
