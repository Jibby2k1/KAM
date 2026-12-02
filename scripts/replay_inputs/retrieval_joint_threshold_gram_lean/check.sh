#!/bin/sh
set -eu
mathlib=$(CDPATH= cd -- "${1:?built Mathlib v4.23.0 checkout required}" && pwd)
lean=${2:?absolute Lean 4.23.0 executable required}
python=${3:-python3}
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)

case "$("$lean" --version)" in
  'Lean (version 4.23.0,'*) ;;
  *) printf '%s\n' 'Lean 4.23.0 required' >&2; exit 1 ;;
esac
[ "$(cat "$mathlib/lean-toolchain")" = leanprover/lean4:v4.23.0 ]
cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c SHA256SUMS
else
  shasum -a 256 -c SHA256SUMS
fi
umask 077
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-e502.XXXXXX")
trap 'rm -f "$scratch/RetrievalJointThreshold.olean" "$scratch/axioms" "$scratch/fixture"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for lean_dependency in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
  export LEAN_PATH="$LEAN_PATH:$lean_dependency"
done
"$lean" -DwarningAsError=true -o "$scratch/RetrievalJointThreshold.olean" RetrievalJointThreshold.lean
"$lean" -DwarningAsError=true AuditRetrievalJointThreshold.lean > "$scratch/axioms"
cmp "$scratch/axioms" lean-audit.txt
"$python" -B - "$scratch/axioms" <<'PY'
from pathlib import Path
import re
import sys

source = Path("RetrievalJointThreshold.lean").read_text()
assert not re.search(r"\b(sorry|admit|axiom)\b", source)
names = re.findall(r"^theorem (\w+)", source, re.M)
audit = Path(sys.argv[1]).read_text()
pattern = r"^'KAM\.RetrievalJointThreshold\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])"
matches = list(re.finditer(pattern, audit, re.M))
assert [match[1] for match in matches] == names and len(names) == 13
assert "\n".join(match[0] for match in matches) + "\n" == audit
for match in matches:
    dependencies = {item.strip() for item in match[2].split(",")} if match[2] else set()
    assert dependencies <= {"propext", "Classical.choice", "Quot.sound"}
PY
"$python" -B fixture_e502.py > "$scratch/fixture"
cmp "$scratch/fixture" exact-fixture.json
printf '%s\n' 'Verified 13 Lean theorems and independent exact-rational fixtures.'
