#!/bin/sh
set -eu

mathlib=$(CDPATH= cd -- "${1:?pinned built Mathlib checkout required}" && pwd)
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

assert sys.version_info >= (3, 10)
root = Path(sys.argv[1])
git_meta = root / ".git"
if git_meta.is_file():
    git_meta = (root / git_meta.read_text().strip().removeprefix("gitdir: ")).resolve()
common = git_meta
if (git_meta / "commondir").is_file():
    common = (git_meta / (git_meta / "commondir").read_text().strip()).resolve()
head = (git_meta / "HEAD").read_text().strip()
if head.startswith("ref: "):
    ref = head[5:]
    files = [base / ref for base in (git_meta, common) if (base / ref).is_file()]
    if files:
        head = files[0].read_text().strip()
    else:
        head = next(line.split()[0] for line in (common / "packed-refs").read_text().splitlines()
                    if line.endswith(" " + ref))
assert head == "37df177aaa770670452312393d4e84aaad56e7b6", "Mathlib v4.23.0 commit required"
base = root / ".lake" / "build" / "lib" / "lean"
assert (base / "Mathlib" / "Algebra" / "Field" / "Basic.olean").is_file(), "built Mathlib libraries required"
deps = sorted((root / ".lake" / "packages").glob("*/.lake/build/lib/lean"))
print(":".join(map(str, (base, *deps))))
PY
)

cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c SHA256SUMS
else
    shasum -a 256 -c SHA256SUMS
fi
scratch=$(mktemp -d "$here/.replay.XXXXXX")
trap 'rm -f "$scratch/ModularOddWalkIdentifiability.olean" "$scratch/axioms.txt" "$scratch/fixture.json"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$libraries"
"$lean" -DwarningAsError=true -o "$scratch/ModularOddWalkIdentifiability.olean" ModularOddWalkIdentifiability.lean
"$lean" -DwarningAsError=true AuditModularOddWalkIdentifiability.lean > "$scratch/axioms.txt"
cmp "$scratch/axioms.txt" lean-audit.txt

"$python" -B - "$scratch/axioms.txt" <<'PY'
from pathlib import Path
import re
import sys

source = Path("ModularOddWalkIdentifiability.lean").read_text()
text = Path(sys.argv[1]).read_text()
assert not re.search(r"\b(sorry|admit|axiom)\b", source)
expected = re.findall(r"^theorem (\w+)", source, re.M)
reports = list(re.finditer(
    r"^'KAM\.ModularOddWalkIdentifiability\.(\w+)' (does not depend on any axioms|depends on axioms: \[[^\]]*\])$",
    text, re.M,
))
assert len(expected) == len(reports) == 17
assert "\n".join(item.group(0) for item in reports) + "\n" == text
assert [item.group(1) for item in reports] == expected
for item in reports:
    report = item.group(2)
    if report != "does not depend on any axioms":
        axioms = {item.strip() for item in report.split("[", 1)[1][:-1].split(",")}
        assert axioms <= {"propext", "Classical.choice", "Quot.sound"}
PY

"$python" -B verify_small_graphs.py > "$scratch/fixture.json"
cmp "$scratch/fixture.json" exact-fixture.json
printf '%s\n' 'All 17 named theorems, allowed axioms, and exhaustive generated fixtures verified.'
