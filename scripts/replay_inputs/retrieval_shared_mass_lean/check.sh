#!/bin/sh
set -eu
mathlib=$(CDPATH= cd -- "${1:?pinned built Mathlib checkout required}" && pwd)
lean=${2:?Lean 4.23.0 executable required}
python=${3:?Python 3.11 or later executable required}
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
case "$("$lean" --version)" in
 'Lean (version 4.23.0,'*) ;;
 *) printf '%s\n' 'Lean 4.23.0 required' >&2; exit 1 ;;
esac
[ "$(cat "$mathlib/lean-toolchain")" = 'leanprover/lean4:v4.23.0' ]
[ "$(cat "$mathlib/.git/HEAD")" = '37df177aaa770670452312393d4e84aaad56e7b6' ]
cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c E469_STAGE.sha256
else
  shasum -a 256 -c E469_STAGE.sha256
fi
umask 077
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-shared-mass-e469.XXXXXX")
trap 'rm -f "$scratch/RidgeLikelihoodCertificate.olean" "$scratch/OpposingObjectives.olean" "$scratch/SharedMassBalance.olean" "$scratch/axioms" "$scratch/fixture"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dependency in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
 export LEAN_PATH="$LEAN_PATH:$dependency"
done
for name in RidgeLikelihoodCertificate OpposingObjectives SharedMassBalance; do
 "$lean" -DwarningAsError=true -o "$scratch/$name.olean" "$name.lean"
done
"$lean" -DwarningAsError=true AuditSharedMassBalance.lean > "$scratch/axioms"
cmp "$scratch/axioms" lean-audit.txt
"$python" -B - "$scratch/axioms" <<'PY'
from hashlib import sha256
from pathlib import Path
import re
import sys
parents={'RidgeLikelihoodCertificate.lean':'9a9cebeac1abd781e9889a53490f35732d339483bd0054274c66bd31f7ba720a',
         'OpposingObjectives.lean':'776cabe1be1dfb0997a73d3456f2409317462c05712e62436716bed64b8bd990'}
for name,pin in parents.items():
 assert sha256(Path(name).read_bytes()).hexdigest()==pin
source=Path('SharedMassBalance.lean').read_text()
assert not re.search(r'\b(sorry|admit|axiom)\b',source)
audit=Path(sys.argv[1]).read_text()
pattern=r"^'KAM\.SharedMassBalance\.(\w+)' (does not depend on any axioms|depends on axioms: \[[^\]]*\])$"
rows=list(re.finditer(pattern,audit,re.M))
assert '\n'.join(r.group(0) for r in rows)+'\n'==audit
assert len(rows)==22 and [r.group(1) for r in rows]==re.findall(r'^theorem (\w+)',source,re.M)
for r in rows:
 if '[' in r.group(2):
  found={i.strip() for i in r.group(2).split('[',1)[1][:-1].split(',')}
  assert found<={'propext','Classical.choice','Quot.sound'}
PY
"$python" -B fixture_e469.py > "$scratch/fixture"
cmp exact-fixture.json "$scratch/fixture"
printf '%s\n' 'Verified 22 Lean theorems, 875 rational checks, and 36 stationary roots.'
