#!/bin/sh
set -eu
mathlib=$(CDPATH= cd -- "${1:?built Mathlib v4.23.0 required}" && pwd)
lean=${2:?Lean 4.23.0 executable required}
python=${3:?Python 3.9+ executable required}
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
case "$("$lean" --version)" in
  'Lean (version 4.23.0,'*) ;;
  *) printf '%s\n' 'Lean 4.23.0 required' >&2; exit 1 ;;
esac
"$python" -B - "$mathlib" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])
assert (root / 'lean-toolchain').read_text().strip() == 'leanprover/lean4:v4.23.0'
metadata = root / '.git'
if metadata.is_file():
    pointer = metadata.read_text().strip()
    assert pointer.startswith('gitdir: ')
    metadata = (root / pointer.removeprefix('gitdir: ')).resolve()
commit = (metadata / 'HEAD').read_text().strip()
if commit.startswith('ref: '):
    ref = commit.removeprefix('ref: ')
    common_file = metadata / 'commondir'
    common = (metadata / common_file.read_text().strip()).resolve() if common_file.exists() else metadata
    local = next((root / ref for root in (metadata, common) if (root / ref).is_file()), None)
    if local is None:
        commit = next(line.split()[0] for line in (common / 'packed-refs').read_text().splitlines()
                      if line.endswith(' ' + ref))
    else:
        commit = local.read_text().strip()
assert commit == '37df177aaa770670452312393d4e84aaad56e7b6'
PY
cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c SHA256SUMS
else
  shasum -a 256 -c SHA256SUMS
fi
umask 077
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-product-margin-e629.XXXXXX")
trap 'rm -f "$scratch/ProductMargin.olean" "$scratch/axioms" "$scratch/fixture"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dependency in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
  export LEAN_PATH="$LEAN_PATH:$dependency"
done
"$lean" -DwarningAsError=true -o "$scratch/ProductMargin.olean" ProductMargin.lean
"$lean" -DwarningAsError=true AuditProductMargin.lean > "$scratch/axioms"
cmp "$scratch/axioms" lean-audit.txt
"$python" -B - "$scratch/axioms" <<'PY'
from pathlib import Path
import re
import sys

source = Path('ProductMargin.lean').read_text()
assert not re.search(r'\b(sorry|admit|axiom)\b', source)
names = re.findall(r'^theorem (\w+)', source, re.M)
audit = Path(sys.argv[1]).read_text()
rows = list(re.finditer(
    r"^'ProductMargin\.(\w+)' (does not depend on any axioms|depends on axioms: \[[^\]]*\])$", audit, re.M))
assert len(names) == 11 and names == [row.group(1) for row in rows]
assert '\n'.join(row.group() for row in rows) + '\n' == audit
for row in rows:
    dependency = row.group(2)
    if '[' in dependency:
        assert {item.strip() for item in dependency.split('[', 1)[1][:-1].split(',')} <= {
            'propext', 'Classical.choice', 'Quot.sound'}
PY
"$python" -B fixture_product_margin.py > "$scratch/fixture"
cmp "$scratch/fixture" exact-fixture.json
printf '%s\n' 'Verified eleven warning-free E629 Lean theorems, standard axioms and independent exact fixtures.'
