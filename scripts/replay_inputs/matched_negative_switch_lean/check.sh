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

assert sys.version_info >= (3, 10)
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
PY_TOOLS
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c E667_SOURCE.sha256
else
  shasum -a 256 -c E667_SOURCE.sha256
fi
umask 077
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-matched-negative-switch-lean.XXXXXX")
trap 'rm -f "$scratch"/*.olean "$scratch/audit" "$scratch/generated"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dep in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
  export LEAN_PATH="$LEAN_PATH:$dep"
done
"$lean" -DwarningAsError=true -o "$scratch/PositiveRankOneLogistic.olean" PositiveRankOneLogistic.lean
"$lean" -DwarningAsError=true -o "$scratch/MatchedNegativeSwitch.olean" MatchedNegativeSwitch.lean
"$lean" -DwarningAsError=true AuditMatchedNegativeSwitch.lean > "$scratch/audit"
cmp "$scratch/audit" lean-audit.txt
"$py" -B - "$scratch/audit" <<'PY_AUDIT'
from pathlib import Path
import re
import sys

source = Path("MatchedNegativeSwitch.lean").read_text()
assert not re.search(r"\b(sorry|admit|axiom|native_decide)\b", source)
names = re.findall(r"^theorem (\w+)", source, re.M)
audit = Path(sys.argv[1]).read_text().strip()
pattern = r"'KAM\.MatchedNegativeSwitch\.(\w+)' depends on axioms: \[([^]]+)\]"
rows = list(re.finditer(pattern, audit))
assert len(names) == len(set(names)) == len(rows) == 20
assert [r.group(1) for r in rows] == names
assert "\n".join(r.group() for r in rows) == audit
for row in rows:
    assert set(re.split(r",\s*", row.group(2))) <= {"propext", "Classical.choice", "Quot.sound"}
print("Verified 20 Lean theorems against standard axioms.")
PY_AUDIT
"$py" -B fixture_e667.py > "$scratch/generated"
cmp "$scratch/generated" generated.safe.json
printf '%s\n' 'Reproduced the exact matched negative-switch and cycle-rank fixtures.'
