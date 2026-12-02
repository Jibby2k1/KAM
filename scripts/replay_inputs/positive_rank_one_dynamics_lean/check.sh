#!/bin/sh
set -eu
mathlib=$(CDPATH= cd -- "${1:?built Mathlib v4.23.0 required}" && pwd)
lean=${2:?absolute Lean 4.23.0 executable required}
python=${3:-python3}
cd "$(dirname "$0")"
case "$("$lean" --version)" in 'Lean (version 4.23.0,'*) ;; *) exit 2 ;; esac
[ "$(git -C "$mathlib" rev-parse HEAD)" = 37df177aaa770670452312393d4e84aaad56e7b6 ]
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c E526_STAGE.sha256
else
  shasum -a 256 -c E526_STAGE.sha256
fi
umask 077
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-e526-lean.XXXXXX")
trap 'rm -f "$scratch"/*.olean "$scratch/audit" "$scratch/fixture"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dep in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do export LEAN_PATH="$LEAN_PATH:$dep"; done
for module in BipartiteScoreGauge PositiveRankOneLogistic PositiveRankOneSquared SignedFactorCoordinates; do
  "$lean" -DwarningAsError=true -o "$scratch/$module.olean" "$module.lean"
done
"$lean" -DwarningAsError=true AuditPositiveRankOne.lean > "$scratch/audit"
cmp "$scratch/audit" lean-audit.txt
"$python" -B - "$scratch/audit" <<'PY_E526'
from pathlib import Path
from hashlib import sha256
import re
import sys

ancestor = Path('BipartiteScoreGauge.lean').read_bytes()
assert sha256(ancestor).hexdigest() == '439da52b3ae8111a92f07bb358aa4ca1275962d1897e0ae6f99fde257d010054'
modules = ('PositiveRankOneLogistic', 'PositiveRankOneSquared', 'SignedFactorCoordinates')
names = []
for module in modules:
    source = Path(module + '.lean').read_text()
    assert not re.search(r'\b(sorry|admit|axiom)\b', source)
    names += [f'{module}.{name}' for name in re.findall(r'^theorem (\w+)', source, re.M)]
audit = Path(sys.argv[1]).read_text()
pattern = r"^'KAM\.(\w+\.\w+)' (does not depend on any axioms|depends on axioms: \[[^\]]*\])$"
rows = list(re.finditer(pattern, audit, re.M))
assert '\n'.join(row.group() for row in rows) + '\n' == audit
assert len(set(names)) == len(names) == len(rows) and names == [row.group(1) for row in rows]
for row in rows:
    noted = row.group(2)
    if '[' in noted:
        assert set(re.split(r',\s*', noted.split('[', 1)[1][:-1])) <= {'propext', 'Classical.choice', 'Quot.sound'}
print(f'Verified {len(names)} new Lean theorems with standard axioms.')
PY_E526
"$python" -B fixture_e526.py > "$scratch/fixture"
cmp "$scratch/fixture" exact-fixture.json
printf '%s\n' 'Reproduced independent squared, logistic and graph sign fixtures.'
