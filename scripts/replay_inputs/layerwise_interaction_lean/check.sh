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
trap 'rm -f "$scratch/LayerwiseInteraction.olean" "$scratch/axioms" "$scratch/exact"; rmdir "$scratch"' EXIT
cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c SHA256SUMS
else
    shasum -a 256 -c SHA256SUMS
fi
LEAN_PATH="$scratch:$libraries" "$lean" -DwarningAsError=true -o "$scratch/LayerwiseInteraction.olean" LayerwiseInteraction.lean
LEAN_PATH="$scratch:$libraries" "$lean" -DwarningAsError=true AuditLayerwiseInteraction.lean > "$scratch/axioms"
cmp "$scratch/axioms" lean-audit.txt
"$python" -B - "$scratch/axioms" <<'PY'
import re
import sys
from pathlib import Path

source = Path('LayerwiseInteraction.lean').read_text()
raw = Path(sys.argv[1]).read_text()
assert not re.search(r'\b(sorry|admit|axiom)\b', source)
expected = re.findall(r'^theorem (\w+)', source, re.M)
found = re.findall(r"^'KAM\.LayerwiseInteraction\.(\w+)' (does not depend on any axioms|depends on axioms: \[[^\]]*\])$", raw, re.M)
assert len(found) == len(expected) == 11
assert [name for name, _ in found] == expected
for _, report in found:
    if report == 'does not depend on any axioms':
        continue
    axioms = {p.strip() for p in report.split('[', 1)[1][:-1].split(',')}
    assert axioms <= {'propext', 'Classical.choice', 'Quot.sound'}
PY
"$python" -B verify_exact.py > "$scratch/exact"
cmp "$scratch/exact" exact-fixture.json
printf '%s\n' 'All eleven statements and the independent exact-rational fixture rechecked.'
