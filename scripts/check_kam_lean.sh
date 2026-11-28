#!/usr/bin/env bash
set -euo pipefail

mathlib_dir=${1:?Usage: check_kam_lean.sh PINNED_MATHLIB_CHECKOUT}
repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
expected=37df177aaa770670452312393d4e84aaad56e7b6
[[ "$(git -C "$mathlib_dir" rev-parse HEAD)" == "$expected" ]]
verification_dir=$(mktemp -d)
trap 'rm -rf -- "$verification_dir"' EXIT
cd "$mathlib_dir"
lake env lean --version

for name in EvidenceBinding SiLUBinding EvidenceLoss HardRead RoutingDepth ProtectedShortlist BlockMassCertificate; do
    source="$repo_dir/docs/research/$name.lean"
    audit="$verification_dir/$name.lean"
    cp "$source" "$audit"
    printf '\n' >> "$audit"
    awk -v module="KAM.$name" '/^theorem / { print "#print axioms " module "." $2 }' "$source" >> "$audit"
    lake env lean -DwarningAsError=true --root="$verification_dir" "$audit" > "$verification_dir/$name.log"
    python3 - "$source" "$verification_dir/$name.log" <<'PY'
import hashlib
from pathlib import Path
import re
import sys

source, report = map(Path, sys.argv[1:])
text = source.read_text()
names = re.findall(r"^theorem (\w+)", text, re.M)
rows = report.read_text().splitlines()
assert len(rows) == len(names), rows
standard = {"propext", "Classical.choice", "Quot.sound"}
for name, row in zip(names, rows):
    prefix = f"'KAM.{source.stem}.{name}' "
    assert row.startswith(prefix), row
    axiom = re.fullmatch(r"depends on axioms: \[([^\]]*)\]", row[len(prefix):])
    if axiom:
        assert set(filter(None, axiom[1].split(", "))) <= standard, row
    else:
        assert row[len(prefix):] == "does not depend on any axioms", row
print(source.name, hashlib.sha256(source.read_bytes()).hexdigest())
print(*rows, sep="\n")
PY
done
