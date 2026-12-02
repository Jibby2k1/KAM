#!/bin/sh
set -eu
mathlib=${1:?pinned Mathlib checkout required}
lean=${2:?Lean executable required}
lake=${3:?Lake executable required}
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
test "$(git -C "$mathlib" rev-parse HEAD)" = 37df177aaa770670452312393d4e84aaad56e7b6
case "$("$lean" --version)" in
    "Lean (version 4.23.0,"*) ;;
    *) printf '%s\n' 'Lean 4.23.0 required.' >&2; exit 1 ;;
esac
libraries=$(cd "$mathlib" && "$lake" env printenv LEAN_PATH)
scratch=$(mktemp -d)
trap 'rm -f "$scratch/AdditiveLogitInteraction.olean" "$scratch/LogitResidualBounds.olean" "$scratch/axioms" "$scratch/rational"; rmdir "$scratch"' EXIT
cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c SHA256SUMS
else
    shasum -a 256 -c SHA256SUMS
fi
LEAN_PATH="$scratch:$libraries" "$lean" -DwarningAsError=true -o "$scratch/AdditiveLogitInteraction.olean" AdditiveLogitInteraction.lean
LEAN_PATH="$scratch:$libraries" "$lean" -DwarningAsError=true -o "$scratch/LogitResidualBounds.olean" LogitResidualBounds.lean
LEAN_PATH="$scratch:$libraries" "$lean" -DwarningAsError=true AuditLogitResidualBounds.lean > "$scratch/axioms"
cmp "$scratch/axioms" lean-audit.txt
python3 -B - "$scratch/axioms" <<'PY'
import re
import sys
from pathlib import Path

source = Path('LogitResidualBounds.lean').read_text()
raw = Path(sys.argv[1]).read_text()
expected = re.findall(r'^theorem (\w+)', source, re.M)
found = re.findall(r"^'KAM\.LogitResidualBounds\.(\w+)' (does not depend on any axioms|depends on axioms: \[[^\]]*\])$", raw, re.M)
assert len(found) == raw.count("'KAM.LogitResidualBounds.") == len(expected) == 13
assert [name for name, _ in found] == expected
for _, report in found:
    if report == 'does not depend on any axioms':
        continue
    axioms = {p.strip() for p in report.split('[', 1)[1][:-1].split(',')}
    assert axioms <= {'propext', 'Classical.choice', 'Quot.sound'}
PY
python3 -B verify_rational.py > "$scratch/rational"
cmp "$scratch/rational" rational-fixture.json
printf '%s\n' 'All thirteen residual statements and three generated exact-rational fixture groups rechecked.'
