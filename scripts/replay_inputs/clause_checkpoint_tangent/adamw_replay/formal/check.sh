#!/bin/sh
set -eu
test "$#" -eq 2
mathlib=$(cd "$1" && pwd)
lean=$2
cd "$(dirname "$0")"
audit=$(mktemp /tmp/kam-teacher-diagonal-lean.XXXXXXXX)
trap 'rm -f "$audit"' EXIT
export LEAN_PATH="$mathlib/.lake/build/lib/lean"
for dep in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do export LEAN_PATH="$LEAN_PATH:$dep"; done
"$lean" -DwarningAsError=true TeacherDiagonalGradient.lean > "$audit"
cmp "$audit" lean-axioms.txt
test "$(grep -Fc 'depends on axioms:' "$audit")" -eq 9
if grep -Fq 'sorryAx' "$audit"; then exit 1; fi
printf '%s\n' 'Verified nine statements and the exact standard-axiom audit.'
