#!/bin/sh
set -eu

mathlib=$(CDPATH= cd -- "${1:?built Mathlib v4.23.0 required}" && pwd)
lean=${2:?absolute Lean 4.23.0 executable required}
python=${3:-python3}
cd "$(dirname "$0")"
case "$("$lean" --version)" in 'Lean (version 4.23.0,'*) ;; *) exit 2 ;; esac

"$python" -B - "$mathlib" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1]) / ".git"
head = (root / "HEAD").read_text().strip()
if head.startswith("ref: "):
    reference = head[5:]
    entry = root / reference
    if entry.is_file():
        head = entry.read_text().strip()
    else:
        head = next(line.split()[0] for line in (root / "packed-refs").read_text().splitlines()
                    if len(line.split()) == 2 and line.split()[1] == reference)
assert head == "37df177aaa770670452312393d4e84aaad56e7b6"
PY

if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c E664_SOURCE.sha256
else
  shasum -a 256 -c E664_SOURCE.sha256
fi

umask 077
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-weighted-midpoint.XXXXXX")
trap 'rm -f "$scratch/WeightedMidpoint.olean" "$scratch/SmoothWeightedMidpoint.olean" "$scratch/audit" "$scratch/generated"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dep in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
  export LEAN_PATH="$LEAN_PATH:$dep"
done

"$lean" -DwarningAsError=true -o "$scratch/WeightedMidpoint.olean" WeightedMidpoint.lean
"$lean" -DwarningAsError=true -o "$scratch/SmoothWeightedMidpoint.olean" SmoothWeightedMidpoint.lean
"$lean" -DwarningAsError=true AuditWeightedMidpoint.lean > "$scratch/audit"
cmp "$scratch/audit" lean-audit.txt
"$python" -B - "$scratch/audit" <<'PY'
from pathlib import Path
import re
import sys

source = "\n".join(Path(f).read_text() for f in ("WeightedMidpoint.lean", "SmoothWeightedMidpoint.lean"))
assert not re.search(r"\b(sorry|admit|axiom|native_decide)\b", source)
names = re.findall(r"^theorem (\w+)", source, re.M)
audit = Path(sys.argv[1]).read_text().strip()
rows = list(re.finditer(r"'WeightedMidpoint\.(\w+)' depends on axioms: \[([^]]+)\]", audit))
assert len(names) == len(set(names)) == len(rows) == 18
assert [row.group(1) for row in rows] == names
assert "\n".join(row.group() for row in rows) == audit
for row in rows:
    assert set(re.split(r",\s*", row.group(2))) <= {"propext", "Classical.choice", "Quot.sound"}
print("Verified 18 Lean theorems with only standard axioms.")
PY

"$python" -B fixture_e664.py > "$scratch/generated"
cmp "$scratch/generated" generated.safe.json
printf '%s\n' 'Reproduced BF16 lattice, exact couplings and subset-sum checks.'
