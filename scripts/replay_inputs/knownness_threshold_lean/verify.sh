#!/bin/sh
set -eu
: "${MATHLIB_DIR:?Use an installed Mathlib v4.23.0 checkout with its build dependencies}"
lean=${LEAN_EXE:-lean}
lake=${LAKE_EXE:-lake}
python=${PYTHON_EXE:-python3}
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$script_dir"
expected=37df177aaa770670452312393d4e84aaad56e7b6
[ "$(git -C "$MATHLIB_DIR" rev-parse HEAD)" = "$expected" ]
version=$("$lean" --version)
case "$version" in
  "Lean (version 4.23.0,"*) ;;
  *) printf '%s\n' "Wrong Lean compiler version: $version" >&2; exit 1 ;;
esac
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT HUP INT TERM
lib=$(cd "$MATHLIB_DIR" && "$lake" env printenv LEAN_PATH)
LEAN_PATH="$scratch:$lib" "$lean" -DwarningAsError=true -o "$scratch/KnownnessThresholdSweep.olean" KnownnessThresholdSweep.lean
LEAN_PATH="$scratch:$lib" "$lean" -DwarningAsError=true AuditKnownnessThresholdSweep.lean > "$scratch/audit.txt"
cmp "$scratch/audit.txt" axiom-audit.txt
"$python" -B exact_fixture.py > "$scratch/generated.json"
cmp "$scratch/generated.json" generated-exact-receipt.json
"$python" -B - "$scratch/audit.txt" <<'PY'
import re
import sys
from pathlib import Path

source = Path("KnownnessThresholdSweep.lean").read_text()
audit = Path(sys.argv[1]).read_text()
expected = set(re.findall(r"^theorem (\w+)", source, flags=re.M))
observed = re.findall(r"'KAM.KnownnessThresholdSweep.(\w+)' depends on axioms: \[([^]]+)\]", audit)
assert len(observed) == len(expected) == 26 and {n for n, _ in observed} == expected
assert all(set(a.replace("\n", "").split(", ")) == {"propext","Classical.choice","Quot.sound"}
           for _, a in observed)
print("26 Lean theorem declarations checked with warnings as errors. Standard axioms only.")
PY
