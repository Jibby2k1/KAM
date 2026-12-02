#!/bin/sh
set -eu
mathlib=$(CDPATH= cd -- "${1:?pinned built Mathlib checkout required}" && pwd)
lean=${2:?Lean 4.23.0 executable required}
python=${3:?Python 3.11 executable required}
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
case "$("$lean" --version)" in
 'Lean (version 4.23.0,'*) ;;
 *) printf '%s\n' 'Lean 4.23.0 required' >&2; exit 1 ;;
esac
[ "$(cat "$mathlib/lean-toolchain")" = 'leanprover/lean4:v4.23.0' ]
[ "$(cat "$mathlib/.git/HEAD")" = '37df177aaa770670452312393d4e84aaad56e7b6' ]
cd "$here"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-center-e463.XXXXXX")
trap 'rm -f "$scratch/CenterResidualMargin.olean" "$scratch/axioms"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dependency in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
 export LEAN_PATH="$LEAN_PATH:$dependency"
done
"$lean" -DwarningAsError=true -o "$scratch/CenterResidualMargin.olean" CenterResidualMargin.lean
"$lean" -DwarningAsError=true AuditCenterResidualMargin.lean > "$scratch/axioms"
cmp "$scratch/axioms" lean-audit.txt
"$python" -B - "$scratch/axioms" <<'PY'
from pathlib import Path
import re
import sys
source=Path('CenterResidualMargin.lean').read_text()
assert not re.search(r'\b(sorry|admit|axiom)\b',source)
audit=Path(sys.argv[1]).read_text()
pattern=r"^'KAM\.CenterResidualMargin\.(\w+)' (does not depend on any axioms|depends on axioms: \[[^\]]*\])$"
rows=list(re.finditer(pattern,audit,re.M))
assert '\n'.join(r.group(0) for r in rows)+'\n'==audit
assert len(rows)==5 and [r.group(1) for r in rows]==re.findall(r'^theorem (\w+)',source,re.M)
for r in rows:
 if '[' in r.group(2):
  found={i.strip() for i in r.group(2).split('[',1)[1][:-1].split(',')}
  assert found<={'propext','Classical.choice','Quot.sound'}
PY
printf '%s\n' 'Verified five exact Lean statements.'
