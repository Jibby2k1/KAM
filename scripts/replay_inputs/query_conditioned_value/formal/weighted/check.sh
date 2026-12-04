#!/bin/sh
set -eu
mathlib=$(cd "${1:?built Mathlib directory required}" && pwd)
lean=${2:?absolute Lean executable required}
cd "$(dirname "$0")"
audit=$(mktemp "${TMPDIR:-/tmp}/kam-weighted-key-value-audit.XXXXXXXX")
trap 'rm -f "$audit"' EXIT
export LEAN_PATH="$mathlib/.lake/build/lib/lean"
for directory in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
    export LEAN_PATH="$LEAN_PATH:$directory"
done
"$lean" -DwarningAsError=true WeightedKeyValueCovariance.lean > "$audit"
cmp "$audit" lean-axioms.txt
test "$(grep -Fc 'depends on axioms:' "$audit")" -eq 7
if grep -Fq 'sorryAx' "$audit"; then exit 1; fi
printf '%s\n' 'Verified seven weighted key–value covariance theorems and the exact axiom audit.'
