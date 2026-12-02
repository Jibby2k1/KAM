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
scratch=$(mktemp -d /tmp/kam-endpoint-scale.XXXXXX)
trap 'rm -f "$scratch/TwinSharedBias.olean" "$scratch/EndpointScaleDirection.olean" "$scratch/axioms" "$scratch/fixture"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dep in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
  export LEAN_PATH="$LEAN_PATH:$dep"
done
"$lean" -DwarningAsError=true -o "$scratch/TwinSharedBias.olean" TwinSharedBias.lean
"$lean" -DwarningAsError=true -o "$scratch/EndpointScaleDirection.olean" EndpointScaleDirection.lean
"$lean" -DwarningAsError=true AuditEndpointScaleDirection.lean > "$scratch/axioms"
cmp "$scratch/axioms" lean-audit.txt
"$python" -B - "$scratch/axioms" <<'PY'
from pathlib import Path
import re
import sys

source=Path('EndpointScaleDirection.lean').read_text()
assert __import__('hashlib').sha256(Path('TwinSharedBias.lean').read_bytes()).hexdigest()=='1b6c2646018cedd05965ef1cf8ea72721941addf0f7e8e72707dee375faf3512'
assert not re.search(r'\b(sorry|admit|axiom)\b',source)
names=re.findall(r'^theorem (\w+)',source,re.M)
audit=Path(sys.argv[1]).read_text().strip()
assert audit.startswith("'")
rows=["'" + " ".join(chunk.split()) for chunk in audit[1:].split("\n'")]
syntax=r"'KAM\.EndpointScaleDirection\.(\w+)' (does not depend on any axioms|depends on axioms: \[([^]]*)\])"
checked=[]
for line in rows:
    parsed=re.fullmatch(syntax,line)
    assert parsed, line
    checked.append(parsed[1])
    assert not parsed[3] or set(parsed[3].split(', ')) <= {'propext','Classical.choice','Quot.sound'}
assert checked==names and len(checked)==21
PY
"$python" -B fixture_e498.py > "$scratch/fixture"
cmp "$scratch/fixture" exact-fixture.json
printf '%s\n' 'Verified 21 new warning-free Lean theorems plus pinned E454 and independent exact rational fixtures.'
