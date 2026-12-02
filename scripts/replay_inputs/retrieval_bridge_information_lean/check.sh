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
test "$(git -C "$mathlib" rev-parse HEAD)" = 37df177aaa770670452312393d4e84aaad56e7b6
cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c SHA256SUMS
else
  shasum -a 256 -c SHA256SUMS
fi

module=Mathlib/LinearAlgebra/Matrix/SchurComplement
"$python" -B - "$mathlib/$module.lean" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys
assert sha256(Path('GaussianRidgeUpdate.lean').read_bytes()).hexdigest() == '1b0475c1f48e54177632e40740cf68751867a739a9d40ff964e49055d5897db9'
assert sha256(Path(sys.argv[1]).read_bytes()).hexdigest() == 'd70b9d053e7e780ee8bafb1d3a85ed2c8fd63e2ef2c7bc3152f541efe5c9a878'
PY
umask 077
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-bridge-information.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
base=$mathlib/.lake/build/lib/lean
export LEAN_PATH="$scratch:$base"
for dependency in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
  export LEAN_PATH="$LEAN_PATH:$dependency"
done
if [ ! -f "$base/$module.olean" ]; then
  overlay=$scratch/overlay
  "$python" -B overlay_mathlib.py "$base" "$overlay"
  export LEAN_PATH="$scratch:$overlay:$LEAN_PATH"
  (cd "$mathlib" && "$lean" -DwarningAsError=true -o "$overlay/$module.olean" "$module.lean")
fi
"$lean" -DwarningAsError=true -o "$scratch/GaussianRidgeUpdate.olean" GaussianRidgeUpdate.lean
"$lean" -DwarningAsError=true -o "$scratch/BridgeInformation.olean" BridgeInformation.lean
"$lean" -DwarningAsError=true AuditBridgeInformation.lean > "$scratch/axioms"
cmp "$scratch/axioms" lean-audit.txt
"$python" -B - "$scratch/axioms" <<'PY'
from pathlib import Path
import re
import sys
source = Path("BridgeInformation.lean").read_text()
audit = Path(sys.argv[1]).read_text()
assert not re.search(r"\b(sorry|admit|axiom)\b", source)
names = re.findall(r"^theorem (\w+)", source, re.M)
entries = list(re.finditer(
    r"^'KAM\.BridgeInformation\.(\w+)' (does not depend on any axioms|depends on axioms: \[[^\]]*\])$",
    audit, re.M,
))
assert "\n".join(entry.group(0) for entry in entries) + "\n" == audit
assert [name for name, _ in (entry.groups() for entry in entries)] == names
assert len(names) == 16
for _, result in (entry.groups() for entry in entries):
    if "[" in result:
        dependencies = {x.strip() for x in result.split("[", 1)[1][:-1].split(",")}
        assert dependencies <= {"propext", "Classical.choice", "Quot.sound"}
PY
"$python" -B fixture_bridge_information.py > "$scratch/fixture"
cmp "$scratch/fixture" exact-fixture.json
printf '%s\n' 'Verified 16 theorems and independent exact rational matrix fixtures.'
