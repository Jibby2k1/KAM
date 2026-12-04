#!/bin/sh
set -eu

if [ "$#" -ne 3 ]; then
    printf '%s\n' 'Usage: sh check.sh MATHLIB_CHECKOUT LEAN_EXECUTABLE READER_VALUE_CAPACITY_LEAN' >&2
    exit 2
fi
mathlib=$(cd "$1" && pwd)
lean=$(command -v "$2")
lean=$(cd "$(dirname "$lean")" && pwd)/$(basename "$lean")
parent_dir=$(cd "$(dirname "$3")" && pwd)
test "$(basename "$3")" = ReaderValueCapacity.lean
parent="$parent_dir/ReaderValueCapacity.lean"
parent_sha=2691ef0ddea900811f2b9bb1847eac68428df3f72247adcb8d3b3a217e9378b3
if command -v sha256sum >/dev/null; then
    actual_sha=$(sha256sum "$parent" | cut -d' ' -f1)
else
    actual_sha=$(shasum -a 256 "$parent" | cut -d' ' -f1)
fi
test "$actual_sha" = "$parent_sha"

temp_dir=$(cd "${TMPDIR:-/tmp}" && pwd)
audit=$(mktemp -d "$temp_dir/kam-projected-gradient-controls.XXXXXXXX")
trap 'rm -rf "$audit"' EXIT
cd "$(dirname "$0")"
export LEAN_PATH="$audit:$mathlib/.lake/build/lib/lean"
for directory in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
    if [ -d "$directory" ]; then export LEAN_PATH="$LEAN_PATH:$directory"; fi
done

if ! (cd "$parent_dir" && "$lean" -DwarningAsError=true -o "$audit/ReaderValueCapacity.olean" ReaderValueCapacity.lean) > "$audit/parent.log"; then
    cat "$audit/parent.log" >&2
    exit 1
fi
"$lean" -DwarningAsError=true ProjectedGradientControls.lean > "$audit/audit.txt"
cmp "$audit/audit.txt" lean-axioms.txt
test "$(grep -Fc 'depends on axioms:' "$audit/audit.txt")" -eq 12
if grep -Fq 'sorryAx' "$audit/audit.txt" "$audit/parent.log"; then exit 1; fi
printf '%s\n' 'Verified twelve matched gradient-control statements and the exact axiom audit.'
