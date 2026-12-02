#!/bin/sh
set -eu
[ "$#" -eq 3 ]
mathlib=$(CDPATH= cd -- "$1" && pwd)
lean=$2
python=$3
cd "$(dirname "$0")"
case "$("$lean" --version)" in
  'Lean (version 4.23.0,'*) ;;
  *) printf '%s\n' 'Lean 4.23.0 required' >&2; exit 1 ;;
esac
[ "$(git -C "$mathlib" rev-parse HEAD)" = 37df177aaa770670452312393d4e84aaad56e7b6 ]
shasum -a 256 -c SHA256SUMS
umask 077
scratch=$(mktemp -d /tmp/kam-twin-bias-error.XXXXXX)
trap 'rm -f "$scratch/TwinBiasError.olean" "$scratch/axioms" "$scratch/fixture"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dependency in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
  export LEAN_PATH="$LEAN_PATH:$dependency"
done
"$lean" -DwarningAsError=true -o "$scratch/TwinBiasError.olean" TwinBiasError.lean
"$lean" -DwarningAsError=true AuditTwinBiasError.lean > "$scratch/axioms"
cmp "$scratch/axioms" lean-audit.txt
"$python" -B - "$scratch/axioms" <<'PY'
from pathlib import Path
import re
import sys

proof = Path("TwinBiasError.lean").read_text()
assert not re.search(r"\b(sorry|admit|axiom)\b", proof)
names = re.findall(r"^theorem (\w+)", proof, re.M)
rows = Path(sys.argv[1]).read_text().splitlines()
syntax = r"'KAM\.TwinBiasError\.(\w+)' (does not depend on any axioms|depends on axioms: \[([^]]*)\])"
found = []
for row in rows:
    match = re.fullmatch(syntax, row)
    assert match, row
    found.append(match[1])
    assert not match[3] or set(match[3].split(", ")) <= {"propext", "Classical.choice", "Quot.sound"}
assert found == names and len(names) == 12
PY
"$python" -B fixture_e462.py > "$scratch/fixture"
cmp "$scratch/fixture" exact-fixture.json
printf '%s\n' 'Verified 12 Lean theorems and all independent exact rational fixtures.'
