#!/bin/sh
set -eu
mathlib=${1:?pinned built Mathlib checkout required}
lean=${2:?Lean executable required}
lake=${3:?Lake executable required}
python=${4:-python3}
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
test "$(git -C "$mathlib" rev-parse HEAD)" = 37df177aaa770670452312393d4e84aaad56e7b6
case "$("$lean" --version)" in
    'Lean (version 4.23.0,'*) ;;
    *) printf '%s\n' 'Lean 4.23.0 required.' >&2; exit 1 ;;
esac
libraries=$(cd "$mathlib" && "$lake" env printenv LEAN_PATH)
scratch=$(mktemp -d)
trap 'rm -f "$scratch/FactorialStateProjection.olean" "$scratch/NormalizationFactorial.olean" "$scratch/axioms" "$scratch/fixture"; rmdir "$scratch"' EXIT
cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c SHA256SUMS
else
    shasum -a 256 -c SHA256SUMS
fi
LEAN_PATH="$scratch:$libraries" "$lean" -DwarningAsError=true -o "$scratch/FactorialStateProjection.olean" FactorialStateProjection.lean
LEAN_PATH="$scratch:$libraries" "$lean" -DwarningAsError=true -o "$scratch/NormalizationFactorial.olean" NormalizationFactorial.lean
LEAN_PATH="$scratch:$libraries" "$lean" -DwarningAsError=true AuditNormalizationFactorial.lean > "$scratch/axioms"
cmp "$scratch/axioms" lean-audit.txt
"$python" -B - "$scratch/axioms" <<'PY'
import re
import sys
from pathlib import Path

source = Path("NormalizationFactorial.lean").read_text()
raw = Path(sys.argv[1]).read_text()
assert not re.search(r"\b(sorry|admit|axiom)\b", source)
expected = re.findall(r"^theorem (\w+)", source, re.M)
found = re.findall(r"^'KAM\.NormalizationFactorial\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])$", raw, re.M)
assert [name for name, _ in found] == expected and len(expected) == 7
for _, axioms in found:
    assert {a.strip() for a in axioms.split(",") if a.strip()} <= {"propext", "Classical.choice", "Quot.sound"}
PY
"$python" -B verify_exact.py > "$scratch/fixture"
cmp "$scratch/fixture" exact-fixture.json
printf '%s\n' 'Seven warnings-as-errors Lean statements and the independent fixture rechecked.'
