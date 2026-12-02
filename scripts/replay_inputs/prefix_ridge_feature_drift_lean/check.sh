#!/bin/sh
set -eu
mathlib=${1:?pinned built Mathlib checkout required}
lean=${2:?Lean executable required}
lake=${3:?Lake executable required}
python=${4:-python3}
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
test "$(git -C "$mathlib" rev-parse HEAD)" = 37df177aaa770670452312393d4e84aaad56e7b6
case "$("$lean" --version)" in
    'Lean (version 4.23.0,'*) ;;
    *) printf '%s\n' 'Lean 4.23.0 required.' >&2; exit 1 ;;
esac
libraries=$(cd "$mathlib" && "$lake" env printenv LEAN_PATH)
scratch=$(mktemp -d)
trap 'rm -f "$scratch/GaussianRidgeUpdate.olean" "$scratch/PrefixRidgeFeatureDrift.olean" "$scratch/axioms" "$scratch/exact"; rmdir "$scratch"' EXIT
cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c SHA256SUMS
else
    shasum -a 256 -c SHA256SUMS
fi
export LEAN_PATH="$scratch:$libraries"
"$lean" -DwarningAsError=true -o "$scratch/GaussianRidgeUpdate.olean" GaussianRidgeUpdate.lean
"$lean" -DwarningAsError=true -o "$scratch/PrefixRidgeFeatureDrift.olean" PrefixRidgeFeatureDrift.lean
"$lean" -DwarningAsError=true AuditPrefixRidgeFeatureDrift.lean > "$scratch/axioms"
cmp "$scratch/axioms" lean-audit.txt
"$python" -B - "$scratch/axioms" <<'PY'
from hashlib import sha256
from pathlib import Path
import re
import sys

assert sys.version_info >= (3, 10)
assert sha256(Path('GaussianRidgeUpdate.lean').read_bytes()).hexdigest() == '1b0475c1f48e54177632e40740cf68751867a739a9d40ff964e49055d5897db9'
source = Path('PrefixRidgeFeatureDrift.lean').read_text()
raw = Path(sys.argv[1]).read_text()
assert not re.search(r'\b(sorry|admit|axiom)\b', source)
expected = re.findall(r'^theorem (\w+)', source, re.M)
found = re.findall(r"^'KAM\.PrefixRidgeFeatureDrift\.(\w+)' (does not depend on any axioms|depends on axioms: \[[^\]]*\])$", raw, re.M)
assert len(found) == len(expected) == 10
assert [name for name, _ in found] == expected
for _, report in found:
    if report != 'does not depend on any axioms':
        axioms = {item.strip() for item in report.split('[', 1)[1][:-1].split(',')}
        assert axioms <= {'propext', 'Classical.choice', 'Quot.sound'}
PY
"$python" -B verify_exact.py > "$scratch/exact"
cmp "$scratch/exact" exact-fixture.json
printf '%s\n' 'All ten new theorems and the exact ridge fixture rechecked.'
