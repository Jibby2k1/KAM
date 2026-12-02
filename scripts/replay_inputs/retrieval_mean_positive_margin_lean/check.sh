#!/bin/sh
set -eu
mathlib=$(CDPATH= cd -- "${1:?built Mathlib v4.23.0 checkout required}" && pwd)
lean=${2:?Lean 4.23.0 executable required}
python=${3:-python3}
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)

case "$("$lean" --version)" in
  'Lean (version 4.23.0,'*) ;;
  *) printf '%s\n' 'Lean 4.23.0 required' >&2; exit 1 ;;
esac
# Read the pinned dependency's local revision without running Git.
"$python" -B - "$mathlib" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])
metadata = root / ".git"
assert metadata.is_dir(), "use the built pinned Mathlib checkout"
head = (metadata / "HEAD").read_text().strip()
if head.startswith("ref: refs/"):
    ref = head.removeprefix("ref: ")
    path = metadata / ref
    if path.is_file():
        head = path.read_text().strip()
    else:
        packed = (metadata / "packed-refs").read_text().splitlines()
        head, = (row.split()[0] for row in packed if row.endswith(" " + ref))
assert head == "37df177aaa770670452312393d4e84aaad56e7b6"
assert (root / "lean-toolchain").read_text().strip() == "leanprover/lean4:v4.23.0"
PY

cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c SHA256SUMS
else
  shasum -a 256 -c SHA256SUMS
fi

umask 077
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-multi-positive-margin.XXXXXX")
trap 'rm -f "$scratch/MultiPositiveMargin.olean" "$scratch/axioms" "$scratch/fixture"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dependency in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
  export LEAN_PATH="$LEAN_PATH:$dependency"
done
"$lean" -DwarningAsError=true -o "$scratch/MultiPositiveMargin.olean" MultiPositiveMargin.lean
"$lean" -DwarningAsError=true AuditMultiPositiveMargin.lean > "$scratch/axioms"
cmp "$scratch/axioms" lean-audit.txt
"$python" -B - "$scratch/axioms" <<'PY'
from pathlib import Path
import re
import sys

source = Path("MultiPositiveMargin.lean").read_text()
audit = Path(sys.argv[1]).read_text()
assert not re.search(r"\b(sorry|admit|axiom|native_decide)\b", source)
names = re.findall(r"^theorem (\w+)", source, re.M)
entries = list(re.finditer(
    r"^'KAM\.MultiPositiveMargin\.(\w+)' (does not depend on any axioms|depends on axioms: \[[^\]]*\])$",
    audit, re.M,
))
assert "\n".join(entry.group(0) for entry in entries) + "\n" == audit
matches = [entry.groups() for entry in entries]
assert len(names) == len(matches) == 15
assert [name for name, _ in matches] == names
for _, result in matches:
    if "[" in result:
        dependencies = {x.strip() for x in result.split("[", 1)[1][:-1].split(",")}
        assert dependencies <= {"propext", "Classical.choice", "Quot.sound"}
PY
"$python" -B fixture_multi_positive_margin.py > "$scratch/fixture"
cmp "$scratch/fixture" exact-fixture.json
printf '%s\n' 'Verified 15 theorems and the independent finite enumeration.'
