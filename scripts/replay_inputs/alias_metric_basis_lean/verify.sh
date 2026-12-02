#!/bin/sh
set -eu
: "${MATHLIB_DIR:?Supply the pinned Mathlib v4.23.0 checkout}"
lean=${LEAN_EXE:-lean}
lake=${LAKE_EXE:-lake}
pyd=${PYTHON_EXE:-python3}
cd "$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)"
test "$(git -C "$MATHLIB_DIR" rev-parse HEAD)" = 37df177aaa770670452312393d4e84aaad56e7b6
case "$("$lean" --version)" in
  "Lean (version 4.23.0,"*) ;;
  *) exit 1 ;;
esac
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT HUP INT TERM
lib=$(cd "$MATHLIB_DIR" && "$lake" env printenv LEAN_PATH)
LEAN_PATH="$lib" "$lean" -DwarningAsError=true -o "$tmp/AliasMetricBasis.olean" AliasMetricBasis.lean > "$tmp/audit"
cmp "$tmp/audit" AXIOM_AUDIT.txt
"$pyd" -B exact_fixture.py > "$tmp/fixture"
cmp "$tmp/fixture" GENERATED_EXACT.json
"$pyd" -B - <<'PY'
from pathlib import Path
import re
src=Path("AliasMetricBasis.lean").read_text()
expected=set(re.findall(r"^theorem (\w+)",src,re.M))
raw=Path("AXIOM_AUDIT.txt").read_text()
axioms=set(re.findall(r"\w+", " ".join(re.findall(r"depends on axioms: \[([^]]+)\]",raw,re.S))))
found=re.findall(r"^'AliasMetricBasis\.(\w+)' (?:depends on axioms:|does not depend on any axioms)",raw,re.M)
assert len(expected)==len(found)==7 and set(found)==expected
assert axioms<={"propext","Classical","choice","Quot","sound"} and "sorryAx" not in raw
print("Seven scoped Lean theorems verified with warnings-as-errors and standard axioms only.")
PY
