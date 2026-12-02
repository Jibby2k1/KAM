#!/bin/sh
set -eu
mathlib=$(CDPATH= cd -- "${1:?built Mathlib v4.23.0 required}" && pwd)
lean=${2:?absolute Lean 4.23.0 executable required}
python=${3:-python3}
cd "$(dirname "$0")"
case "$("$lean" --version)" in 'Lean (version 4.23.0,'*) ;; *) exit 2 ;; esac
[ "$(git -C "$mathlib" rev-parse HEAD)" = 37df177aaa770670452312393d4e84aaad56e7b6 ]
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c SHA256SUMS
else
  shasum -a 256 -c SHA256SUMS
fi
umask 077
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-train-null-width.XXXXXX")
trap 'rm -f "$scratch/TrainNullFixedWidth.olean" "$scratch/audit" "$scratch/fixture"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dep in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do export LEAN_PATH="$LEAN_PATH:$dep"; done
"$lean" -DwarningAsError=true -o "$scratch/TrainNullFixedWidth.olean" TrainNullFixedWidth.lean
"$lean" -DwarningAsError=true AuditTrainNullFixedWidth.lean > "$scratch/audit"
cmp "$scratch/audit" lean-audit.txt
"$python" -B - "$scratch/audit" <<'PY'
from pathlib import Path
import re
import sys
source = Path('TrainNullFixedWidth.lean').read_text()
assert not re.search(r'\b(sorry|admit|axiom)\b', source)
names = re.findall(r'^theorem (\w+)', source, re.M)
audit = Path(sys.argv[1]).read_text()
pattern = r"^'KAM\.TrainNullFixedWidth\.(\w+)' (does not depend on any axioms|depends on axioms: \[[^\]]*\])$"
rows = list(re.finditer(pattern, audit, re.M))
assert '\n'.join(row.group() for row in rows) + '\n' == audit
assert names == [row.group(1) for row in rows] and len(names) == 13
for row in rows:
    evidence = row.group(2)
    if '[' in evidence:
        assert set(re.split(r',\s*', evidence.split('[', 1)[1][:-1])) <= {'propext', 'Classical.choice', 'Quot.sound'}
PY
"$python" -B fixture_e493.py > "$scratch/fixture"
cmp "$scratch/fixture" exact-fixture.json
printf '%s\n' 'Verified 13 warning-free Lean theorems and exact rank and direction checks.'
