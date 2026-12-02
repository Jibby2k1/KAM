#!/bin/sh
set -eu

mathlib=${1:?pinned built Mathlib checkout required}
lean=${2:?Lean executable required}
lake=${3:?Lake executable required}
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
test "$(git -C "$mathlib" rev-parse HEAD)" = 37df177aaa770670452312393d4e84aaad56e7b6
case "$("$lean" --version)" in
    'Lean (version 4.23.0,'*) ;;
    *) printf '%s\n' 'Lean 4.23.0 required.' >&2; exit 1 ;;
esac

libraries=$(cd "$mathlib" && "$lake" env printenv LEAN_PATH)
scratch=$(mktemp -d)
trap 'rm -f "$scratch"/*.olean "$scratch"/SoftmaxStability.lean "$scratch"/GuardedKeyBlend.lean "$scratch/axioms"; rmdir "$scratch"' EXIT
cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c SHA256SUMS
else
    shasum -a 256 -c SHA256SUMS
fi

export LEAN_PATH="$scratch:$libraries"
cp ../../../docs/research/SoftmaxStability.lean ../guarded_key_blend_lean/GuardedKeyBlend.lean "$scratch/"
(cd "$scratch"
 "$lean" -DwarningAsError=true -o SoftmaxStability.olean SoftmaxStability.lean
 "$lean" -DwarningAsError=true -o GuardedKeyBlend.olean GuardedKeyBlend.lean)
"$lean" -DwarningAsError=true -o "$scratch/GuardedKeyShortlist.olean" GuardedKeyShortlist.lean
"$lean" -DwarningAsError=true AuditGuardedKeyShortlist.lean > "$scratch/axioms"
cmp "$scratch/axioms" lean-audit.txt

"${PYTHON311:-python3.11}" -B - "$scratch/axioms" <<'PY'
import re
import sys
from pathlib import Path

source = Path('GuardedKeyShortlist.lean').read_text()
audit = Path(sys.argv[1]).read_text()
assert not re.search(r'\b(sorry|admit|axiom)\b', source), 'Unverified declaration'
names = re.findall(r'^theorem (\w+)', source, re.M)
entries = re.findall(
    r"^'KAM\.GuardedKeyShortlist\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])$",
    audit,
    re.M,
)
assert len(names) == 12 and names == [name for name, _ in entries], 'Incomplete axiom audit'
standard = {'propext', 'Classical.choice', 'Quot.sound'}
for name, axioms in entries:
    assert {axiom.strip() for axiom in axioms.split(',') if axiom.strip()} <= standard, name
PY

"${PYTHON311:-python3.11}" -B generated_shortlist_fixture.py | diff -u generated-shortlist.json -
printf '%s\n' 'Twelve Lean theorems replayed with warnings as errors and standard axioms only.'
