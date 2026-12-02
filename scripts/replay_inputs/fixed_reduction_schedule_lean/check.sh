#!/bin/sh
set -eu
mathlib=${1:?pinned Mathlib checkout required}
lean=${2:?Lean executable required}
lake=${3:?Lake executable required}
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
test "$(git -C "$mathlib" rev-parse HEAD)" = 37df177aaa770670452312393d4e84aaad56e7b6
case "$("$lean" --version)" in
    "Lean (version 4.23.0,"*) ;;
    *) printf '%s\n' 'Lean 4.23.0 required.' >&2; exit 1;;
esac
libs=$(cd "$mathlib" && "$lake" env printenv LEAN_PATH)
scratch=$(mktemp -d)
trap 'rm -f "$scratch/FixedReductionSchedule.olean" "$scratch/axioms" "$scratch/fixture"; rmdir "$scratch"' EXIT
cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c SHA256SUMS
else
    shasum -a 256 -c SHA256SUMS
fi
LEAN_PATH="$libs" "$lean" -DwarningAsError=true -o "$scratch/FixedReductionSchedule.olean" FixedReductionSchedule.lean
LEAN_PATH="$scratch:$libs" "$lean" -DwarningAsError=true AuditFixedReductionSchedule.lean > "$scratch/axioms"
cmp "$scratch/axioms" lean-audit.txt
python3 -B - "$scratch/axioms" <<'PY'
from pathlib import Path
import re
import sys

source = Path("FixedReductionSchedule.lean").read_text()
names = re.findall(r"^theorem (\w+)", source, re.M)
report = Path(sys.argv[1]).read_text()
statements = re.findall(r"^'KAM\.FixedReductionSchedule\.(\w+)' (does not depend on any axioms|depends on axioms: \[[^\]]*\])$", report, re.M)
assert len(statements) == len(names) == 9 and [name for name, _ in statements] == names
for _, line in statements:
    if "[" in line:
        assert {x.strip() for x in line.split("[", 1)[1][:-1].split(",")} <= {"propext", "Classical.choice", "Quot.sound"}
PY
python3 -B verify_integer.py > "$scratch/fixture"
cmp "$scratch/fixture" integer-fixture.json
printf '%s\n' 'Verified nine statements, standard axioms and exact arithmetic fixtures.'
