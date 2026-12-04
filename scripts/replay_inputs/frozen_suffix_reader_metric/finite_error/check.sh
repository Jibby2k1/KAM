#!/bin/sh
set -eu

if [ "$#" -ne 2 ]; then
    printf '%s\n' 'Usage: sh check.sh MATHLIB_CHECKOUT LEAN_EXECUTABLE' >&2
    exit 2
fi
mathlib=$(cd "$1" && pwd)
lean=$(command -v "$2")
lean=$(cd "$(dirname "$lean")" && pwd)/$(basename "$lean")
temp_dir=$(cd "${TMPDIR:-/tmp}" && pwd)

cd "$(dirname "$0")"
parent_dir=$(cd ../../suffix_write_response/formal && pwd)
parent="$parent_dir/SuffixResponse.lean"
parent_sha=6833a189ccc7e419f5acff4a4ef7241e71abd6f331b761c941e09c4b8a5e59ab
if command -v sha256sum >/dev/null; then
    actual_sha=$(sha256sum "$parent" | cut -d' ' -f1)
else
    actual_sha=$(shasum -a 256 "$parent" | cut -d' ' -f1)
fi
if [ "$actual_sha" != "$parent_sha" ]; then
    printf '%s\n' 'The existing SuffixResponse.lean dependency differs from the audited source.' >&2
    exit 1
fi

audit=$(mktemp -d "$temp_dir/kam-represented-odd-error.XXXXXXXX")
trap 'rm -rf "$audit"' EXIT
export LEAN_PATH="$audit:$mathlib/.lake/build/lib/lean"
for directory in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
    if [ -d "$directory" ]; then export LEAN_PATH="$LEAN_PATH:$directory"; fi
done

if ! (cd "$parent_dir" && "$lean" -DwarningAsError=true -o "$audit/SuffixResponse.olean" SuffixResponse.lean) > "$audit/parent.log"; then
    cat "$audit/parent.log" >&2
    exit 1
fi
"$lean" -DwarningAsError=true RepresentedOddError.lean > "$audit/audit.txt"
cmp "$audit/audit.txt" lean-axioms.txt
test "$(grep -Fc 'depends on axioms:' "$audit/audit.txt")" -eq 5
if grep -Fq 'sorryAx' "$audit/audit.txt"; then exit 1; fi
printf '%s\n' 'Verified five represented odd-response statements and the exact axiom audit.'
