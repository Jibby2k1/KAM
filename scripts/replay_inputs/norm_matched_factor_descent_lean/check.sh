#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 && $# != 4 ]]; then
  printf 'Usage: %s MATHLIB LEAN PYTHON [E340_SOURCE]\n' "$0"
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
mathlib=$(cd "$1" && pwd)
lean=$2
python=$3
e340_source=""
if [[ $# == 4 ]]; then
  e340_source=$(cd "$4" && pwd)
fi

test "$(git -C "$mathlib" rev-parse HEAD)" = 37df177aaa770670452312393d4e84aaad56e7b6
"$lean" --version | grep -F 'version 4.23.0' >/dev/null
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$here"
shasum -a 256 -c SHA256SUMS
cp NormMatchedFactorDescent.lean AuditNormMatchedFactorDescent.lean "$tmp/"
export LEAN_PATH="$tmp:$(find "$mathlib/.lake" -type d -path '*/build/lib/lean' -print | paste -sd : -)"
cd "$tmp"
"$lean" -DwarningAsError=true -o NormMatchedFactorDescent.olean NormMatchedFactorDescent.lean
"$lean" -DwarningAsError=true AuditNormMatchedFactorDescent.lean > lean-audit.txt
cmp lean-audit.txt "$here/lean-audit.txt"

"$python" -B - <<'PY'
import re
from pathlib import Path

audit = Path('lean-audit.txt').read_text()
pattern = re.compile(
    r"^'KAM\.NormMatchedFactorDescent\.(\w+)' "
    r"(?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])$",
    re.M,
)
entries = pattern.findall(audit)
source = Path('NormMatchedFactorDescent.lean').read_text()
theorems = re.findall(r'^theorem (\w+)', source, re.M)
assert len(entries) == len(theorems) == 15 and not pattern.sub('', audit).strip()
assert [name for name, _ in entries] == theorems
assert all(
    {word.strip() for word in body.split(',') if word.strip()}
    <= {'propext', 'Classical.choice', 'Quot.sound'}
    for _, body in entries
)
PY

"$python" -B "$here/verify_factor_geometry.py" > exact-fixture.json
cmp exact-fixture.json "$here/exact-fixture.json"
if [[ -n "$e340_source" ]]; then
  "$python" -B "$here/verify_factor_geometry.py" --e340-source "$e340_source" > e340-policy-fixture.safe.json
  cmp e340-policy-fixture.safe.json "$here/e340-policy-fixture.safe.json"
  printf 'Verified the generated counterexample with the pinned E340 policy.\n'
fi
printf 'Verified 15 theorems, 5,750 exact direction cases and 105 exact mixture cases.\n'
