#!/bin/sh
set -eu

if [ "$#" -ne 2 ]; then
    printf '%s\n' 'Usage: sh check.sh MATHLIB_CHECKOUT LEAN_EXECUTABLE' >&2
    exit 2
fi
mathlib=$(cd "$1" && pwd)
lean=$(command -v "$2")
lean=$(cd "$(dirname "$lean")" && pwd)/$(basename "$lean")
temp_dir=${TMPDIR:-/tmp}
audit=$(mktemp -d "$temp_dir/kam-three-level-readout.XXXXXXXX")
trap 'rm -rf "$audit"' EXIT

cd "$(dirname "$0")"
export LEAN_PATH="$audit:$mathlib/.lake/build/lib/lean"
for directory in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
    if [ -d "$directory" ]; then export LEAN_PATH="$LEAN_PATH:$directory"; fi
done

(cd ../three_level
 "$lean" -DwarningAsError=true -o "$audit/ThreeLevelLogTilt.olean" ThreeLevelLogTilt.lean) > "$audit/prior"
"$lean" -DwarningAsError=true ThreeLevelReadoutBoundary.lean > "$audit/readout"
cmp "$audit/prior" ../three_level/lean-axioms.txt
cmp "$audit/readout" lean-axioms.txt
test "$(grep -Fc 'depends on axioms:' "$audit/readout")" -eq 9
if grep -Fq 'sorryAx' "$audit/prior" "$audit/readout"; then exit 1; fi
printf '%s\n' 'Verified nine readout statements and the exact axiom audits.'
