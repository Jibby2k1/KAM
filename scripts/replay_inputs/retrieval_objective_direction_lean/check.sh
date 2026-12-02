#!/bin/sh
set -eu
mathlib=$(CDPATH= cd -- "${1:?built Mathlib v4.23.0 required}" && pwd)
lean=${2:?absolute Lean 4.23.0 executable required}
python=${3:-python3}
cd "$(dirname "$0")"
case "$("$lean" --version)" in
  'Lean (version 4.23.0,'*) ;;
  *) printf '%s\n' 'Lean 4.23.0 required' >&2; exit 1 ;;
esac
[ "$(git -C "$mathlib" rev-parse HEAD)" = 37df177aaa770670452312393d4e84aaad56e7b6 ]
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c SHA256SUMS
else
  shasum -a 256 -c SHA256SUMS
fi
umask 077
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-opposing-objectives.XXXXXX")
trap 'rm -f "$scratch/RidgeLikelihoodCertificate.olean" "$scratch/OpposingObjectives.olean" "$scratch/axioms" "$scratch/fixture"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dependency in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
  export LEAN_PATH="$LEAN_PATH:$dependency"
done
"$lean" -DwarningAsError=true -o "$scratch/RidgeLikelihoodCertificate.olean" RidgeLikelihoodCertificate.lean
"$lean" -DwarningAsError=true -o "$scratch/OpposingObjectives.olean" OpposingObjectives.lean
"$lean" -DwarningAsError=true AuditOpposingObjectives.lean > "$scratch/axioms"
cmp "$scratch/axioms" lean-audit.txt
"$python" -B - "$scratch/axioms" <<'PY'
from hashlib import sha256
from pathlib import Path
import re
import sys
assert sha256(Path('RidgeLikelihoodCertificate.lean').read_bytes()).hexdigest()=='9a9cebeac1abd781e9889a53490f35732d339483bd0054274c66bd31f7ba720a'
text=Path('OpposingObjectives.lean').read_text()
assert not re.search(r'\b(sorry|admit|axiom)\b',text)
names=re.findall(r'^theorem (\w+)',text,re.M)
audit=Path(sys.argv[1]).read_text()
pattern=r"^'KAM\.OpposingObjectives\.(\w+)' (does not depend on any axioms|depends on axioms: \[[^\]]*\])$"
rows=list(re.finditer(pattern,audit,re.M))
assert '\n'.join(row.group() for row in rows)+'\n'==audit
assert [r.group(1) for r in rows]==names and len(names)==22
for row in rows:
    assumptions=row.group(2)
    if '[' in assumptions:
        needed={x.strip() for x in assumptions.split('[',1)[1][:-1].split(',')}
        assert needed <= {'propext','Classical.choice','Quot.sound'}
PY
"$python" -B fixture_e464.py > "$scratch/fixture"
cmp "$scratch/fixture" exact-fixture.json
printf '%s\n' 'Verified 22 Lean theorems and 40 independent high-precision objective fixtures.'
