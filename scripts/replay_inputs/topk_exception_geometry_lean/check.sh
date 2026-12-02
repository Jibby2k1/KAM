#!/bin/sh
set -eu
mathlib=$(CDPATH= cd -- "${1:?exact Mathlib checkout required}" && pwd)
lean=${2:?Lean 4.23.0 required}
python=${3:-python3}
cd "$(dirname "$0")"
case "$("$lean" --version)" in 'Lean (version 4.23.0,'*) ;; *) exit 2 ;; esac
[ "$(git -C "$mathlib" rev-parse HEAD)" = 37df177aaa770670452312393d4e84aaad56e7b6 ]
shasum -a 256 -c SHA256SUMS
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-e520.XXXXXX")
trap 'rm -f "$scratch/TopKExceptionGeometry.olean" "$scratch/audit" "$scratch/exact"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dep in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do export LEAN_PATH="$LEAN_PATH:$dep"; done
"$lean" -DwarningAsError=true -o "$scratch/TopKExceptionGeometry.olean" TopKExceptionGeometry.lean
"$lean" -DwarningAsError=true AuditTopKException.lean > "$scratch/audit"
cmp "$scratch/audit" lean-audit.txt
"$python" -B - "$scratch/audit" <<'PY'
from pathlib import Path
import re
import sys

source = Path('TopKExceptionGeometry.lean').read_text()
assert not re.search(r'\b(sorry|admit|axiom)\b', source)
names = re.findall(r'^theorem (\w+)', source, re.M)
pattern = r"'KAM\.TopKExceptionGeometry\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])"
audit = Path(sys.argv[1]).read_text().splitlines()
matches = [re.fullmatch(pattern, item) for item in audit]
assert all(matches) and [m.group(1) for m in matches] == names
assert set(x for m in matches if m.group(2) for x in m.group(2).split(', ')) <= {'propext', 'Classical.choice', 'Quot.sound'}
print(f'Verified {len(names)} Lean theorems and their axioms.')
PY
"$python" -B fixture_e520.py > "$scratch/exact"
cmp "$scratch/exact" exact-fixture.json
cat "$scratch/exact"
