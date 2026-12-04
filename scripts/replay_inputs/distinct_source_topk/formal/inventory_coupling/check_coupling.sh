#!/bin/sh
set -eu
mathlib=$(cd "${1:?built Mathlib directory required}" && pwd)
lean=${2:?absolute Lean executable required}
cd "$(dirname "$0")"
audit=$(mktemp "${TMPDIR:-/tmp}/kam-grouped-coupling.XXXXXXXX")
trap 'rm -f "$audit"' EXIT
export LEAN_PATH="$mathlib/.lake/build/lib/lean"
for directory in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
    export LEAN_PATH="$LEAN_PATH:$directory"
done
"$lean" -DwarningAsError=true GroupedInventoryCoupling.lean > "$audit"
cmp "$audit" lean-axioms.txt
test "$(wc -l < "$audit" | tr -d '[:space:]')" -eq 12
test "$(grep -Fc '[propext, Classical.choice, Quot.sound]' "$audit")" -eq 12
printf '%s\n' 'Verified all 12 grouped coupling statements. The axiom audit matches exactly.'
