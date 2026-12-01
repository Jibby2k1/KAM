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
LEAN_PATH="$scratch:$libraries" "$lean" -DwarningAsError=true -o "$scratch/CausalVisibleCompaction.olean" CausalVisibleCompaction.lean
LEAN_PATH="$scratch:$libraries" "$lean" -DwarningAsError=true AuditCausalVisibleCompaction.lean > "$scratch/axioms"
cmp "$scratch/axioms" lean-audit.txt
python3 -B - "$scratch/axioms" <<'PY'
from pathlib import Path
import re
import sys
reported = Path(sys.argv[1]).read_text().splitlines()
std = {'propext', 'Classical.choice', 'Quot.sound'}
assert len(reported) == 10
for entry in reported:
    assert entry.startswith("'KAM.CausalVisibleCompaction.")
    if entry.endswith('does not depend on any axioms'):
        continue
    match = re.search(r'depends on axioms: \[([^]]+)\]$', entry)
    assert match is not None and {x.strip() for x in match[1].split(',')} <= std
PY
test "$(awk '$1 == "theorem" { n++ } END { print n }' CausalVisibleCompaction.lean)" = 10
python3 -B verify_generated.py > "$scratch/generated-witness.json"
cmp "$scratch/generated-witness.json" generated-witness.json
printf '%s\n' 'Recompiled all ten exact compaction statements and replayed the generated ragged witness.'
