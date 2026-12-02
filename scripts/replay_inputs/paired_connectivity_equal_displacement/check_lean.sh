#!/bin/sh
set -eu
mathlib=$(CDPATH= cd -- "${1:?built Mathlib v4.23.0 required}" && pwd)
lean=${2:?absolute Lean 4.23.0 executable required}
py=${3:-python3}
cd "$(dirname "$0")"
case "$("$lean" --version)" in 'Lean (version 4.23.0,'*) ;; *) exit 2 ;; esac
[ "$(git -C "$mathlib" rev-parse HEAD)" = 37df177aaa770670452312393d4e84aaad56e7b6 ]
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-e534-proof.XXXXXX")
trap 'rm -f "$scratch/EqualDisplacement.olean" "$scratch/audit"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dep in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do export LEAN_PATH="$LEAN_PATH:$dep"; done
"$lean" -DwarningAsError=true -o "$scratch/EqualDisplacement.olean" EqualDisplacement.lean
"$lean" -DwarningAsError=true AuditEqualDisplacement.lean > "$scratch/audit"
cmp "$scratch/audit" lean-audit.txt
"$py" -B - "$scratch/audit" <<'PY_AUDIT'
from pathlib import Path
import re
import sys
src=Path('EqualDisplacement.lean').read_text()
assert not re.search(r'\b(sorry|admit|axiom)\b',src)
names=re.findall(r'^theorem (\w+)',src,re.M)
audit=Path(sys.argv[1]).read_text()
rows=list(re.finditer(r"^'KAM\.EqualDisplacement\.(\w+)' depends on axioms: \[([^\]]*)\]$",audit,re.M))
assert len(names)==6 and names==[r.group(1) for r in rows]
assert '\n'.join(r.group() for r in rows)+'\n'==audit
assert all(set(r.group(2).split(', '))<={'propext','Classical.choice','Quot.sound'} for r in rows)
print('Checked six exact geometry theorems with standard axioms.')
PY_AUDIT
