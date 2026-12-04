#!/bin/sh
set -eu
test "$#" -eq 2
mathlib=$(cd "$1" && pwd)
lean=$2
cd "$(dirname "$0")"
audit=$(mktemp /tmp/kam-finite-dose-lean-audit.XXXXXXXX)
trap 'rm -f "$audit"' EXIT
export LEAN_PATH="$mathlib/.lake/build/lib/lean"
for directory in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
    export LEAN_PATH="$LEAN_PATH:$directory"
done
"$lean" -DwarningAsError=true FiniteDoseIdentifiability.lean > "$audit"
cmp "$audit" lean-axioms.txt
test "$(grep -Fc 'depends on axioms:' "$audit")" -eq 8
if grep -Fq 'sorryAx' "$audit"; then exit 1; fi
printf '%s\n' 'Verified eight finite-dose statements and the exact axiom audit.'
