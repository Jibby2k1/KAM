#!/bin/sh
set -eu

test "$#" -eq 2
mathlib=$(cd "$1" && pwd)
lean=$(command -v "$2")
"$lean" --version | grep -Fq 'version 4.23.0'
export LEAN_PATH="$mathlib/.lake/build/lib/lean"
for library in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
    if [ -d "$library" ]; then
        export LEAN_PATH="$LEAN_PATH:$library"
    fi
done
result=$(mktemp)
trap 'rm -f "$result"' EXIT
cd "$(dirname "$0")"
"$lean" -DwarningAsError=true RowCrossing.lean > "$result"
cmp "$result" lean-axioms.txt
test "$(grep -Fc 'depends on axioms: [propext, Classical.choice, Quot.sound]' "$result")" -eq 5
if grep -Fq sorryAx "$result"; then exit 1; fi
printf '%s\n' 'Verified five strict row-crossing statements.'
