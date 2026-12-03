#!/bin/sh
set -eu
mathlib=$(CDPATH= cd -- "${1:?built Mathlib v4.23.0 required}" && pwd)
lean=${2:?Lean 4.23.0 executable required}
python=${3:?Python 3.11+ executable required}
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
case "$("$lean" --version)" in
  'Lean (version 4.23.0,'*) ;;
  *) printf '%s\n' 'Lean 4.23.0 required' >&2; exit 1 ;;
esac
"$python" -B - "$mathlib" <<'PY'
from pathlib import Path
import sys
root=Path(sys.argv[1])
assert (root/'lean-toolchain').read_text().strip()=='leanprover/lean4:v4.23.0'
metadata=root/'.git'
if metadata.is_file():
    ref=metadata.read_text().strip()
    assert ref.startswith('gitdir: ')
    metadata=(root/ref.removeprefix('gitdir: ')).resolve()
commit=(metadata/'HEAD').read_text().strip()
if commit.startswith('ref: '):
    ref=commit.removeprefix('ref: ')
    common=metadata/'commondir'
    common=(metadata/common.read_text().strip()).resolve() if common.exists() else metadata
    local=next((r/ref for r in (metadata,common) if (r/ref).is_file()),None)
    if local is not None:
        commit=local.read_text().strip()
    else:
        packed=(common/'packed-refs').read_text().splitlines()
        commit=next(line.split()[0] for line in packed if line.endswith(' '+ref))
assert commit=='37df177aaa770670452312393d4e84aaad56e7b6'
PY
cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c SHA256SUMS
else
  shasum -a 256 -c SHA256SUMS
fi
umask 077
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-reference-score-e613.XXXXXX")
trap 'rm -f "$scratch/ReferenceScoreEnergy.olean" "$scratch/axioms" "$scratch/fixture"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dependency in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
  export LEAN_PATH="$LEAN_PATH:$dependency"
done
"$lean" -DwarningAsError=true -o "$scratch/ReferenceScoreEnergy.olean" ReferenceScoreEnergy.lean
"$lean" -DwarningAsError=true AuditReferenceScoreEnergy.lean > "$scratch/axioms"
cmp "$scratch/axioms" lean-audit.txt
"$python" -B - "$scratch/axioms" <<'PY'
from pathlib import Path
import re
import sys
source = Path("ReferenceScoreEnergy.lean").read_text()
assert not re.search(r"\b(sorry|admit|axiom)\b", source)
names = re.findall(r"^theorem (\w+)", source, re.M)
audit = Path(sys.argv[1]).read_text()
results = list(re.finditer(
    r"^'KAM\.ReferenceScoreEnergy\.(\w+)' (does not depend on any axioms|depends on axioms: \[[^\]]*\])$", audit, re.M))
assert len(names) == 16 and names == [r.group(1) for r in results]
assert "\n".join(r.group() for r in results) + "\n" == audit
for row in results:
    dependency = row.group(2)
    if "[" in dependency:
        assert {x.strip() for x in dependency.split("[", 1)[1][:-1].split(",")} <= {
            "propext", "Classical.choice", "Quot.sound"}
PY
"$python" -B fixture_e613.py > "$scratch/fixture"
cmp "$scratch/fixture" exact-fixture.json
printf '%s\n' 'Verified 16 warning-free E613 Lean theorems, standard axiom audit and exact rational fixtures.'
