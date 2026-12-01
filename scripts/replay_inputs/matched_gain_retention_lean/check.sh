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
LEAN_PATH="$scratch:$libraries" "$lean" -DwarningAsError=true -o "$scratch/MatchedGainRetention.olean" MatchedGainRetention.lean
LEAN_PATH="$scratch:$libraries" "$lean" -DwarningAsError=true AuditMatchedGainRetention.lean > "$scratch/axioms"
cmp "$scratch/axioms" lean-audit.txt
python3 -B - "$scratch/axioms" <<'PYTHON'
from pathlib import Path
import re
import sys

reported = re.findall(r"depends on axioms: \[([^]]*)\]", Path(sys.argv[1]).read_text())
standard = {"propext", "Classical.choice", "Quot.sound"}
assert len(reported) == 10
assert all({entry.strip() for entry in names.split(",")} <= standard for names in reported)
PYTHON
test "$(awk '$1 == "theorem" { n++ } END { print n }' MatchedGainRetention.lean)" = 10
test "$(grep -c '^.KAM.MatchedGainRetention\.' "$scratch/axioms")" = 10
python3 -B verify_rational.py
printf '%s\n' 'Recompiled all ten matched-gain statements with warnings as errors and matched their axiom audit.'
