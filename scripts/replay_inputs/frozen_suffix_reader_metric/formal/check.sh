#!/bin/sh
set -eu

if [ "$#" -ne 2 ]; then
    printf '%s\n' 'Usage: sh check.sh MATHLIB_CHECKOUT LEAN_EXECUTABLE' >&2
    exit 2
fi
mathlib=$(cd "$1" && pwd)
lean=$(command -v "$2")
lean=$(cd "$(dirname "$lean")" && pwd)/$(basename "$lean")
temp_dir=$(printenv TMPDIR || true)
if [ -z "$temp_dir" ]; then temp_dir=/tmp; fi

cd "$(dirname "$0")"
audit=$(mktemp "$temp_dir/kam-reader-value-capacity.XXXXXXXX")
trap 'rm -f "$audit"' EXIT

export LEAN_PATH="$mathlib/.lake/build/lib/lean"
for directory in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
    if [ -d "$directory" ]; then export LEAN_PATH="$LEAN_PATH:$directory"; fi
done

"$lean" -DwarningAsError=true ReaderValueCapacity.lean > "$audit"
cmp "$audit" lean-axioms.txt
test "$(grep -Fc 'depends on axioms:' "$audit")" -eq 6
if grep -Fq 'sorryAx' "$audit"; then exit 1; fi
printf '%s\n' 'Verified six reader value capacity statements and the exact axiom audit.'
