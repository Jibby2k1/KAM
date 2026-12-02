#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 ]]; then
  printf 'Usage: %s MATHLIB LEAN PYTHON\n' "$0"
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
mathlib=$(cd "$1" && pwd)
lean=$2
python=$3
test "$(git -C "$mathlib" rev-parse HEAD)" = 37df177aaa770670452312393d4e84aaad56e7b6
"$lean" --version | grep -F 'version 4.23.0' >/dev/null
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$here"
shasum -a 256 -c SHA256SUMS
cp FactorProductConvergence.lean AuditFactorProductConvergence.lean "$tmp/"
export LEAN_PATH="$tmp:$(find "$mathlib/.lake" -type d -path '*/build/lib/lean' -print | paste -sd : -)"
cd "$tmp"
"$lean" -DwarningAsError=true -o FactorProductConvergence.olean FactorProductConvergence.lean
"$lean" -DwarningAsError=true AuditFactorProductConvergence.lean > lean-audit.txt
cmp lean-audit.txt "$here/lean-audit.txt"
"$python" -B - <<'PY'
from pathlib import Path
import re
audit = Path('lean-audit.txt').read_text()
pattern = re.compile(r"^'KAM\.FactorProductConvergence\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])$", re.M)
entries = pattern.findall(audit)
assert len(entries) == 17 and not pattern.sub('', audit).strip()
assert {name for name, _ in entries} == set(re.findall(r'^theorem (\w+)', Path('FactorProductConvergence.lean').read_text(), re.M))
assert all({word.strip() for word in body.split(',') if word.strip()} <= {'propext', 'Classical.choice', 'Quot.sound'} for _, body in entries)
PY
"$python" -B "$here/verify_factor_convergence.py" > exact-fixture.json
cmp exact-fixture.json "$here/exact-fixture.json"
printf 'Verified 17 theorems and 2,531 exact rational checks.\n'
