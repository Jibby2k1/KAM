#!/bin/sh
set -eu
mathlib=$(cd "${1:?built Mathlib directory required}" && pwd)
lean=${2:?absolute Lean executable required}
cd "$(dirname "$0")"
audit=$(mktemp "${TMPDIR:-/tmp}/kam-orthogonal-damping-audit.XXXXXXXX")
trap 'rm -f "$audit"' EXIT
export LEAN_PATH="$mathlib/.lake/build/lib/lean"
for directory in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
    export LEAN_PATH="$LEAN_PATH:$directory"
done
"$lean" -DwarningAsError=true OrthogonalDamping.lean > "$audit"
cmp "$audit" lean-axioms.txt
test "$(grep -Fc 'depends on axioms:' "$audit")" -eq 8
if grep -Fq 'sorryAx' "$audit"; then exit 1; fi
printf '%s\n' 'Verified 8 orthogonal damping statements and the exact axiom audit.'
