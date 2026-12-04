#!/bin/sh
set -eu

if [ "$#" -ne 2 ]; then
    printf '%s\n' 'Usage: sh check.sh MATHLIB_CACHED_TREE LEAN_EXECUTABLE' >&2
    exit 2
fi
mathlib=$(cd "$1" && pwd)
lean=$(command -v "$2")
lean=$(cd "$(dirname "$lean")" && pwd)/$(basename "$lean")
"$lean" --version | grep -Fq 'version 4.23.0'
audit=$(mktemp "${TMPDIR:-/tmp}/kam-oracle-rays.XXXXXXXX")
trap 'rm -f "$audit"' EXIT
cd "$(dirname "$0")"
export LEAN_PATH="$mathlib/.lake/build/lib/lean"
for directory in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
    if [ -d "$directory" ]; then
        export LEAN_PATH="$LEAN_PATH:$directory"
    fi
done
if ! "$lean" -DwarningAsError=true OracleRayScore.lean > "$audit"; then
    cat "$audit" >&2
    exit 1
fi
cmp lean-axioms.txt "$audit"
test "$(grep -Fc 'depends on axioms: [propext, Classical.choice, Quot.sound]' "$audit")" -eq 15
if grep -Fq sorryAx "$audit"; then exit 1; fi
printf '%s\n' 'Verified 15 ray-score statements and their exact cached-mathlib axiom audit.'
