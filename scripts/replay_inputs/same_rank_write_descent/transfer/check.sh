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
work=$(mktemp -d "${TMPDIR:-/tmp}/kam-same-rank-transfer.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cd "$(dirname "$0")"
ancestor=9f22e3f9fe4d14c3eb38a1df37a7d0b7fbb9604357c1a8d95c0cb419beabbefe
if command -v sha256sum >/dev/null; then
    actual=$(sha256sum ../formal/SameRankDescent.lean | cut -d' ' -f1)
else
    actual=$(shasum -a 256 ../formal/SameRankDescent.lean | cut -d' ' -f1)
fi
test "$actual" = "$ancestor"
export LEAN_PATH="$work:$mathlib/.lake/build/lib/lean"
for directory in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
    if [ -d "$directory" ]; then
        export LEAN_PATH="$LEAN_PATH:$directory"
    fi
done
if ! (cd ../formal && "$lean" -DwarningAsError=true -o "$work/SameRankDescent.olean" SameRankDescent.lean) > "$work/parent"; then
    cat "$work/parent" >&2
    exit 1
fi
cmp "$work/parent" ../formal/lean-axioms.txt
if ! "$lean" -DwarningAsError=true SameRankTransfer.lean > "$work/current"; then
    cat "$work/current" >&2
    exit 1
fi
cmp "$work/current" lean-axioms.txt
test "$(grep -Fc 'depends on axioms: [propext, Classical.choice, Quot.sound]' "$work/current")" -eq 10
if grep -Fq sorryAx "$work/current" "$work/parent"; then exit 1; fi
printf '%s\n' 'Verified 10 transfer statements and the exact parent and extension axiom audits.'
