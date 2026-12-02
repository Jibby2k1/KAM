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
trap 'rm -r "$scratch"' EXIT HUP INT TERM
cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c SHA256SUMS
else
    shasum -a 256 -c SHA256SUMS
fi
LEAN_PATH="$scratch:$libraries" "$lean" -DwarningAsError=true -o "$scratch/ExpectedAcquisitionMixture.olean" ExpectedAcquisitionMixture.lean
LEAN_PATH="$scratch:$libraries" "$lean" -DwarningAsError=true AuditExpectedAcquisitionMixture.lean > "$scratch/axioms"
cmp "$scratch/axioms" lean-audit.txt
python3 -B - "$scratch/axioms" <<'PY'
import re
import sys
from pathlib import Path

raw=Path(sys.argv[1]).read_text()
names=re.findall(r"^'KAM\.ExpectedAcquisitionMixture\.(\w+)' (does not depend on any axioms|depends on axioms: \[[^\]]*\])$",raw,re.M)
assert len(names)==raw.count("'KAM.ExpectedAcquisitionMixture.")==11
allowed={'propext','Classical.choice','Quot.sound'}
for _, result in names:
    if result=='does not depend on any axioms':
        continue
    matches=re.fullmatch(r'depends on axioms: \[([^\]]*)\]',result)
    assert matches is not None and {x.strip() for x in matches.group(1).split(',')}<=allowed
PY
python3 -B verify_rational.py
printf '%s\n' 'Recompiled all eleven exact acquisition-mixture statements and verified their axiom report.'
