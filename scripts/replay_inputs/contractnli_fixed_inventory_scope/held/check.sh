#!/bin/sh
set -eu
python=${1:-python3.11}
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c SHA256SUMS
else
  shasum -a 256 -c SHA256SUMS
fi
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-contractnli-held.XXXXXX")
trap 'rm -f "$scratch/fixture"; rmdir "$scratch"' EXIT
"$python" -B fixture.py > "$scratch/fixture"
cmp exact-fixture.safe.json "$scratch/fixture"
"$python" -B - "${2:-}" <<'PY'
from hashlib import sha256
from pathlib import Path
import ast
import sys
from offline_member import plan_member
from scope import (FOOTER_BYTES, FOOTER_PIN, bounded_read, canonical_held_plan, json_bytes, parse_json)
assert Path("held-locked-plan.safe.json").read_bytes() == json_bytes(canonical_held_plan())
receipt=parse_json(Path("inheritance.safe.json").read_bytes())
count=0
for name, contract in receipt.items():
    s=Path(name).read_text()
    funcs={node.name:ast.get_source_segment(s,node) for node in ast.parse(s).body
           if isinstance(node,ast.FunctionDef)}
    for function, pin in contract["unchanged_functions"].items():
        assert sha256(funcs[function].encode()).hexdigest() == pin
        count+=1
assert count == 17
if sys.argv[1]:
    footer=bounded_read(Path(sys.argv[1]),FOOTER_BYTES,FOOTER_PIN)
    plan=plan_member(footer,"test")
    for key, value in plan.items():
        assert canonical_held_plan()[key] == value
PY
printf '%s\n' 'Verified exact V3 parent custody, immutable test plan and all generated fixtures.'
