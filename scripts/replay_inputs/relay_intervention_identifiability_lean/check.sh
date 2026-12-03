#!/bin/sh
set -eu
mathlib=$(CDPATH= cd -- "${1:?built Mathlib v4.23.0 required}" && pwd)
lean=${2:?absolute Lean 4.23.0 executable required}
py=${3:-python3}
cd "$(dirname "$0")"
case "$("$lean" --version)" in 'Lean (version 4.23.0,'*) ;; *) exit 2 ;; esac
"$py" -B - "$mathlib" <<'PY_TOOLS'
from pathlib import Path
import sys
root = Path(sys.argv[1]) / '.git'
head = (root / 'HEAD').read_text().strip()
if head.startswith('ref: '):
    ref = head[5:]
    entry = root / ref
    if entry.is_file():
        head = entry.read_text().strip()
    else:
        head = next(line.split()[0] for line in (root/'packed-refs').read_text().splitlines()
                    if len(line.split()) == 2 and line.split()[1] == ref)
assert head == '37df177aaa770670452312393d4e84aaad56e7b6'
PY_TOOLS
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c RELAY_IDENTIFIABILITY_STAGE.sha256
else
  shasum -a 256 -c RELAY_IDENTIFIABILITY_STAGE.sha256
fi
umask 077
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-relay-id-lean.XXXXXX")
trap 'rm -f "$scratch"/*.olean "$scratch/audit" "$scratch/fixture"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dep in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do export LEAN_PATH="$LEAN_PATH:$dep"; done
for module in LayerwiseCausalSupport RelayInterventionIdentifiability; do
  "$lean" -DwarningAsError=true -o "$scratch/$module.olean" "$module.lean"
done
"$lean" -DwarningAsError=true AuditRelayIntervention.lean > "$scratch/audit"
cmp "$scratch/audit" lean-audit.txt
"$py" -B - "$scratch/audit" <<'PY_AUDIT'
from pathlib import Path
from hashlib import sha256
import re
import sys

assert sha256(Path('LayerwiseCausalSupport.lean').read_bytes()).hexdigest() == (
    '19dda781bfe38e85915f2f3a35a5a3e9801556e303c73cb7f452f912b8a64afe'
)

names=[]
for module in ('RelayInterventionIdentifiability',):
    src=Path(module+'.lean').read_text()
    assert not re.search(r'\b(sorry|admit|axiom)\b',src)
    names.extend(f'{module}.{name}' for name in re.findall(r'^theorem (\w+)',src,re.M))
audit=Path(sys.argv[1]).read_text()
pattern=r"^'KAM\.(\w+\.\w+)' (does not depend on any axioms|depends on axioms: \[[^\]]*\])$"
rows=list(re.finditer(pattern,audit,re.M))
assert len(set(names))==len(names)==len(rows)==12
assert names==[row.group(1) for row in rows]
assert '\n'.join(row.group() for row in rows)+'\n'==audit
for row in rows:
    result=row.group(2)
    if '[' in result:
        assert set(re.split(r',\s*',result.split('[',1)[1][:-1]))<={'propext','Classical.choice','Quot.sound'}
print('Verified 12 Lean theorems and standard axioms.')
PY_AUDIT
"$py" -B fixture_relay_identifiability.py > "$scratch/fixture"
cmp "$scratch/fixture" exact-fixture.json
printf '%s\n' 'Reproduced the exact rational masks, score equivalence and relay replacement fixtures.'
