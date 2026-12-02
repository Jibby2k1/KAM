#!/bin/sh
set -eu

mathlib=$(CDPATH= cd -- "${1:?built Mathlib v4.23.0 checkout required}" && pwd)
lean=${2:?Lean 4.23.0 executable required}
python=${3:-python3}
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)

case "$("$lean" --version)" in
    'Lean (version 4.23.0,'*) ;;
    *) printf '%s\n' 'Lean 4.23.0 required.' >&2; exit 1 ;;
esac

libraries=$("$python" -B - "$mathlib" <<'PY'
from pathlib import Path
import sys

assert sys.version_info >= (3, 9)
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
    locations = (meta / ref, common / ref)
    files = [item for item in locations if item.is_file()]
    head = files[0].read_text().strip() if files else next(
        line.split()[0] for line in (common / "packed-refs").read_text().splitlines()
        if line.endswith(" " + ref)
    )
assert head == "37df177aaa770670452312393d4e84aaad56e7b6", "Mathlib v4.23.0 checkout required"
base = root / ".lake" / "build" / "lib" / "lean"
assert (base / "Mathlib" / "Data" / "Real" / "Basic.olean").is_file()
dependencies = sorted((root / ".lake" / "packages").glob("*/.lake/build/lib/lean"))
print(":".join(map(str, (base, *dependencies))))
PY
)

cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c SHA256SUMS
else
    shasum -a 256 -c SHA256SUMS
fi

umask 077
scratch=$(mktemp -d "$here/.replay.XXXXXX")
trap 'rm -f "$scratch/PrefixPredictionRisk.olean" "$scratch/AdaptiveRiskCounterexamples.olean" "$scratch/axioms.txt" "$scratch/fixture.json"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$libraries"
"$lean" -DwarningAsError=true -o "$scratch/PrefixPredictionRisk.olean" PrefixPredictionRisk.lean
"$lean" -DwarningAsError=true -o "$scratch/AdaptiveRiskCounterexamples.olean" AdaptiveRiskCounterexamples.lean
"$lean" -DwarningAsError=true AuditPrefixPredictionRisk.lean > "$scratch/axioms.txt"
cmp "$scratch/axioms.txt" lean-audit.txt

"$python" -B - "$scratch/axioms.txt" <<'PY'
from pathlib import Path
import re
import sys

source = "\n".join(Path(name).read_text() for name in ("PrefixPredictionRisk.lean", "AdaptiveRiskCounterexamples.lean"))
audit = Path(sys.argv[1]).read_text()
assert not re.search(r"\b(sorry|admit|axiom)\b", source)
names = re.findall(r"^theorem (\w+)", source, re.M)
reports = list(re.finditer(
    r"^'KAM\.PrefixPredictionRisk\.(\w+)' (does not depend on any axioms|depends on axioms: \[[^\]]*\])$",
    audit, re.M,
))
assert len(names) == len(reports) == 25
assert [item.group(1) for item in reports] == names
assert "\n".join(item.group(0) for item in reports) + "\n" == audit
for item in reports:
    if item.group(2).startswith("depends on axioms: "):
        axioms = {dependency.strip() for dependency in item.group(2).split("[", 1)[1][:-1].split(",")}
        assert axioms <= {"propext", "Classical.choice", "Quot.sound"}
PY

"$python" -B verify_rational_risk.py > "$scratch/fixture.json"
cmp "$scratch/fixture.json" exact-fixture.json
printf '%s\n' 'Verified 25 named theorems and the exact generated rational fixture.'
