#!/bin/sh
set -eu
[ "$#" -eq 3 ]
mathlib=$(CDPATH= cd -- "$1" && pwd)
lean=$2
python=$3
cd "$(dirname "$0")"
case "$("$lean" --version)" in
  'Lean (version 4.23.0,'*) ;;
  *) printf '%s\n' 'Lean 4.23.0 required' >&2; exit 1 ;;
esac
"$python" -B - "$mathlib" <<'PY'
from pathlib import Path
import sys

base=Path(sys.argv[1])/'.git'
if base.is_file():
    prefix, p=base.read_text().strip().split(': ',maxsplit=1)
    assert prefix=='gitdir'
    base=(base.parent/p).resolve()
head=(base/'HEAD').read_text().strip()
if head.startswith('ref: '):
    ref=head.removeprefix('ref: ')
    ref_path=base/ref
    if ref_path.is_file():
        head=ref_path.read_text().strip()
    else:
        head=next(line.split()[0] for line in (base/'packed-refs').read_text().splitlines()
                  if len(line.split())==2 and line.split()[1]==ref)
assert head=='37df177aaa770670452312393d4e84aaad56e7b6'
PY
shasum -a 256 -c SHA256SUMS
umask 077
scratch=$(mktemp -d /tmp/kam-factorial-scale.XXXXXX)
trap 'rm -f "$scratch/CenterDirectionFactorial.olean" "$scratch/RetrievalFactorialScale.olean" "$scratch/axioms" "$scratch/fixture"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dep in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
  export LEAN_PATH="$LEAN_PATH:$dep"
done
"$lean" -DwarningAsError=true -o "$scratch/CenterDirectionFactorial.olean" CenterDirectionFactorial.lean
"$lean" -DwarningAsError=true -o "$scratch/RetrievalFactorialScale.olean" RetrievalFactorialScale.lean
"$lean" -DwarningAsError=true AuditRetrievalFactorialScale.lean > "$scratch/axioms"
cmp "$scratch/axioms" lean-audit.txt
"$python" -B - "$scratch/axioms" <<'PY'
from pathlib import Path
import re
import sys

source=Path('RetrievalFactorialScale.lean').read_text()
assert __import__('hashlib').sha256(Path('CenterDirectionFactorial.lean').read_bytes()).hexdigest()=='ec260472197e046456ee438db3606ff2d5bb60106b49fd4c423380ffb8893eb7'
assert not re.search(r'\b(sorry|admit|axiom)\b',source)
names=re.findall(r'^theorem (\w+)',source,re.M)
audit=Path(sys.argv[1]).read_text().strip()
assert audit.startswith("'")
rows=["'" + " ".join(chunk.split()) for chunk in audit[1:].split("\n'")]
syntax=r"'KAM\.RetrievalFactorialScale\.(\w+)' (does not depend on any axioms|depends on axioms: \[([^]]*)\])"
checked=[]
for line in rows:
    parsed=re.fullmatch(syntax,line)
    assert parsed, line
    checked.append(parsed[1])
    assert not parsed[3] or set(parsed[3].split(', ')) <= {'propext','Classical.choice','Quot.sound'}
assert checked==names and len(checked)==27
PY
"$python" -B fixture_e494.py > "$scratch/fixture"
cmp "$scratch/fixture" exact-fixture.json
printf '%s\n' 'Verified 27 new warning-free Lean theorems plus pinned E490 and independent exact rational fixtures.'
