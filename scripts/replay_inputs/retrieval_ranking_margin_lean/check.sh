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
[ "$(git -C "$mathlib" rev-parse HEAD)" = 37df177aaa770670452312393d4e84aaad56e7b6 ]

cd "$here"
expected_parent=1f2cd012a207371f9d0b132c3738d26052723818a6716bfde464c91380e8e124
"$python" -B -c 'from hashlib import sha256; from pathlib import Path; import sys; assert sha256(Path("RankingHull.lean").read_bytes()).hexdigest() == sys.argv[1]' "$expected_parent"
expected_cone=8f741c28b8b2948de44e42147401961f0f284c29699915df33ba9b54212d523b
"$python" -B -c 'from hashlib import sha256; from pathlib import Path; import sys; assert sha256(Path("RankingCone.lean").read_bytes()).hexdigest() == sys.argv[1]' "$expected_cone"
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c SHA256SUMS
else
  shasum -a 256 -c SHA256SUMS
fi

umask 077
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-ranking-margin.XXXXXX")
trap 'rm -f "$scratch/RankingHull.olean" "$scratch/RankingCone.olean" "$scratch/RankingMargin.olean" "$scratch/axioms" "$scratch/fixture"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dependency in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
  export LEAN_PATH="$LEAN_PATH:$dependency"
done
"$lean" -DwarningAsError=true -o "$scratch/RankingHull.olean" RankingHull.lean
"$lean" -DwarningAsError=true -o "$scratch/RankingCone.olean" RankingCone.lean
"$lean" -DwarningAsError=true -o "$scratch/RankingMargin.olean" RankingMargin.lean
"$lean" -DwarningAsError=true AuditRankingMargin.lean > "$scratch/axioms"
cmp "$scratch/axioms" lean-audit.txt
"$python" -B - "$scratch/axioms" <<'PY'
from pathlib import Path
import re
import sys
source = Path("RankingMargin.lean").read_text()
audit = Path(sys.argv[1]).read_text()
assert not re.search(r"\b(sorry|admit|axiom)\b", source)
names = re.findall(r"^theorem (\w+)", source, re.M)
entries = list(re.finditer(
    r"^'KAM\.RankingMargin\.(\w+)' (does not depend on any axioms|depends on axioms: \[[^\]]*\])$",
    audit, re.M,
))
assert "\n".join(entry.group(0) for entry in entries) + "\n" == audit
matches = [entry.groups() for entry in entries]
assert len(names) == len(matches) == 12
assert [name for name, _ in matches] == names
for _, result in matches:
    if "[" in result:
        dependencies = {x.strip() for x in result.split("[", 1)[1][:-1].split(",")}
        assert dependencies <= {"propext", "Classical.choice", "Quot.sound"}
PY
"$python" -B fixture_ranking_margin.py > "$scratch/fixture"
cmp "$scratch/fixture" exact-fixture.json
printf '%s\n' 'Verified 12 theorems and independent exact rational fixtures.'
