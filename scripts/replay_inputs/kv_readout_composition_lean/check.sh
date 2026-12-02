#!/bin/sh
set -eu
mathlib=$(CDPATH= cd -- "${1:?built Mathlib v4.23.0 required}" && pwd)
lean=${2:?absolute Lean 4.23.0 executable required}
python=${3:-python3}
cd "$(dirname "$0")"
case "$("$lean" --version)" in 'Lean (version 4.23.0,'*) ;; *) exit 2 ;; esac
[ "$(git -C "$mathlib" rev-parse HEAD)" = 37df177aaa770670452312393d4e84aaad56e7b6 ]
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c E516_STAGE.sha256
else
  shasum -a 256 -c E516_STAGE.sha256
fi
umask 077
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-e516-audit.XXXXXX")
trap 'rm -f "$scratch/ReadoutComposition.olean" "$scratch/audit" "$scratch/tiny" "$scratch/full"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dep in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do export LEAN_PATH="$LEAN_PATH:$dep"; done
"$lean" -DwarningAsError=true -o "$scratch/ReadoutComposition.olean" ReadoutComposition.lean
"$lean" -DwarningAsError=true AuditReadoutComposition.lean > "$scratch/audit"
cmp "$scratch/audit" lean-audit.txt
"$python" -B - "$scratch/audit" <<'PY_AUDIT'
from pathlib import Path
import re
import sys

source = Path('ReadoutComposition.lean').read_text()
assert not re.search(r'\b(sorry|admit|axiom)\b', source)
names = re.findall(r'^theorem (\w+)', source, re.M)
audit = Path(sys.argv[1]).read_text()
pattern = r"^'KAM\.ReadoutComposition\.(\w+)' (does not depend on any axioms|depends on axioms: \[[^\]]*\])$"
rows = list(re.finditer(pattern, audit, re.M))
assert '\n'.join(row.group() for row in rows) + '\n' == audit
assert len(set(names)) == len(names) == len(rows) and names == [row.group(1) for row in rows]
for row in rows:
    noted = row.group(2)
    if '[' in noted:
        assert set(re.split(r',\s*', noted.split('[', 1)[1][:-1])) <= {'propext', 'Classical.choice', 'Quot.sound'}
print(f'Verified all {len(names)} Lean theorems against the standard axiom set.')
PY_AUDIT
"$python" -B check_rational.py --tiny > "$scratch/tiny"
cmp "$scratch/tiny" tiny-fixture.json
"$python" -B check_rational.py > "$scratch/full"
cmp "$scratch/full" exact-fixture.json
printf '%s\n' 'Reproduced the exact two-slot witness and 4,096 rational attention/readout rosters.'
