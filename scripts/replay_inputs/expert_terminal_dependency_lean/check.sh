#!/bin/sh
set -eu
mathlib=${1:?built Mathlib 4.23.0 checkout required}
lean=${2:?pinned Lean executable required}
lake=${3:?pinned Lake executable required}
python=${4:-python3}
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
export PATH="$(dirname "$lean"):$PATH"

"$python" -B - "$mathlib" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])
metadata = root / ".git"
head = (metadata / "HEAD").read_text().strip()
if head.startswith("ref: "):
    ref = head[5:]
    loose = metadata / ref
    if loose.is_file():
        head = loose.read_text().strip()
    else:
        refs = [line.split() for line in (metadata / "packed-refs").read_text().splitlines()
                if line and line[0] not in "#^"]
        head = dict((name, pin) for pin, name in refs)[ref]
assert head == "37df177aaa770670452312393d4e84aaad56e7b6", "wrong Mathlib source pin"
assert (root / "lean-toolchain").read_text().strip() == "leanprover/lean4:v4.23.0"
PY
case "$("$lean" --version)" in
    'Lean (version 4.23.0,'*'commit 50aaf682e9b74ab92880292a25c68baa1cc81c87,'*) ;;
    *) printf '%s\n' 'Pinned Lean 4.23.0 required.' >&2; exit 1 ;;
esac
libraries=$(cd "$mathlib" && "$lake" env printenv LEAN_PATH)
scratch=$(mktemp -d)
trap 'rm -f "$scratch/TerminalDependency.olean" "$scratch/audit.txt" "$scratch/finite.json"; rmdir "$scratch"' EXIT
cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c SHA256SUMS
else
    shasum -a 256 -c SHA256SUMS
fi
export LEAN_PATH="$scratch:$libraries"
"$lean" -DwarningAsError=true -o "$scratch/TerminalDependency.olean" TerminalDependency.lean
"$lean" -DwarningAsError=true AuditTerminalDependency.lean > "$scratch/audit.txt"
cmp "$scratch/audit.txt" lean-audit.txt
"$python" -B - "$scratch/audit.txt" <<'PY'
from pathlib import Path
import re
import sys

source = Path("TerminalDependency.lean").read_text()
audit = Path(sys.argv[1]).read_text()
assert not re.search(r"\b(sorry|admit|axiom)\b", source), "unverified declaration"
names = re.findall(r"^theorem (\w+)", source, re.M)
records = re.findall(
    r"^'KAM\.TerminalDependency\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])$",
    audit,
    re.M,
)
assert len(names) == 11 and names == [name for name, _ in records], "incomplete axiom audit"
allowed = {"propext", "Classical.choice", "Quot.sound"}
for name, axioms in records:
    assert {ax.strip() for ax in axioms.split(",") if ax.strip()} <= allowed, name
PY
"$python" -B verify_finite.py > "$scratch/finite.json"
cmp "$scratch/finite.json" finite-fixture.json
printf '%s\n' 'Eleven Lean theorems and the independent exact finite checks replayed.'
