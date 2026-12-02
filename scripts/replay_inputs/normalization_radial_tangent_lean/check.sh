#!/bin/sh
set -eu

mathlib=$(CDPATH= cd -- "${1:?built Mathlib v4.23.0 checkout required}" && pwd)
lean=${2:?Lean 4.23.0 executable required}
python=${3:-python3.11}
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)

case "$("$lean" --version)" in
    'Lean (version 4.23.0,'*) ;;
    *) printf '%s\n' 'Lean 4.23.0 required.' >&2; exit 1 ;;
esac

libraries=$("$python" -B - "$mathlib" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])
meta = root / ".git"
if meta.is_file():
    meta = (root / meta.read_text().strip().removeprefix("gitdir: ")).resolve()
common = meta
if (meta / "commondir").is_file():
    common = (meta / (meta / "commondir").read_text().strip()).resolve()
head = (meta / "HEAD").read_text().strip()
if head.startswith("ref: "):
    ref = head[5:]
    choices = (meta / ref, common / ref)
    entries = [item for item in choices if item.is_file()]
    head = entries[0].read_text().strip() if entries else next(
        line.split()[0] for line in (common / "packed-refs").read_text().splitlines() if line.endswith(" " + ref)
    )
assert head == "37df177aaa770670452312393d4e84aaad56e7b6", "Mathlib v4.23.0 checkout required"
base = root / ".lake" / "build" / "lib" / "lean"
assert (base / "Mathlib" / "Data" / "Real" / "Basic.olean").is_file()
packages = sorted((root / ".lake" / "packages").glob("*/.lake/build/lib/lean"))
print(":".join(map(str, (base, *packages))))
PY
)
cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c SHA256SUMS
else
    shasum -a 256 -c SHA256SUMS
fi

umask 077
scratch=$(mktemp -d "$here/.e374-replay.XXXXXX")
trap 'rm -f "$scratch/BlockNormalizationVJP.olean" "$scratch/NormalizationRadialTangent.olean" "$scratch/axioms.txt" "$scratch/exact-fixture.json"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$libraries"
printf '%s  %s\n' 'edd11660a5d4e96945e46f3b3ff83e3c07bc838eff25da722f46e025d450da77' BlockNormalizationVJP.lean |
    if command -v sha256sum >/dev/null 2>&1; then sha256sum -c -; else shasum -a 256 -c -; fi
"$lean" -DwarningAsError=true -o "$scratch/BlockNormalizationVJP.olean" BlockNormalizationVJP.lean
"$lean" -DwarningAsError=true -o "$scratch/NormalizationRadialTangent.olean" NormalizationRadialTangent.lean
"$lean" -DwarningAsError=true AuditNormalizationRadialTangent.lean > "$scratch/axioms.txt"
cmp "$scratch/axioms.txt" lean-audit.txt

"$python" -B - "$scratch/axioms.txt" <<'PY'
from pathlib import Path
import re
import sys

source = Path("NormalizationRadialTangent.lean").read_text()
audit = Path(sys.argv[1]).read_text()
assert not re.search(r"\b(sorry|admit|axiom)\b", source)
names = re.findall(r"^theorem (\w+)", source, re.M)
reports = list(re.finditer(
    r"^'KAM\.NormalizationRadialTangent\.(\w+)' (does not depend on any axioms|depends on axioms: \[[^\]]*\])$",
    audit, re.M,
))
assert len(names) == len(reports) == 40
assert [item.group(1) for item in reports] == names
assert "\n".join(m.group(0) for m in reports) + "\n" == audit
for item in reports:
    if item.group(2).startswith("depends on axioms: "):
        deps = {value.strip() for value in item.group(2).split("[", 1)[1][:-1].split(",")}
        assert deps <= {"propext", "Classical.choice", "Quot.sound"}
PY
"$python" -B verify_radial_tangent.py > "$scratch/exact-fixture.json"
cmp "$scratch/exact-fixture.json" exact-fixture.json
printf '%s\n' 'Verified 40 named theorems and the exact generated rational fixture.'
