#!/bin/sh
# Compile and check the supplied-cue voice binding results.
set -eu
if [ "$#" -ne 3 ]; then
    printf 'usage: %s MATHLIB_DIR LEAN_BIN LAKE_BIN\n' "$0" >&2
    exit 2
fi
mathlib=$1
lean=$2
lake=$3
package=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
case "$("$lean" --version)" in
    *"version 4.23.0,"*"commit 50aaf682e9b74ab92880292a25c68baa1cc81c87,"*) ;;
    *) printf 'Unexpected Lean toolchain.\n' >&2; exit 1 ;;
esac
[ "$(git -C "$mathlib" rev-parse HEAD)" = 37df177aaa770670452312393d4e84aaad56e7b6 ]
(cd "$package" && shasum -a 256 -c SHA256SUMS)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cp "$package/SuppliedEventVoice.lean" "$package/AuditSuppliedEventVoice.lean" "$work/"
(
    cd "$mathlib"
    export LEAN_PATH="$work"
    "$lake" env "$lean" -DwarningAsError=true --root="$work" \
        -o "$work/SuppliedEventVoice.olean" "$work/SuppliedEventVoice.lean"
    "$lake" env "$lean" -DwarningAsError=true --root="$work" \
        "$work/AuditSuppliedEventVoice.lean" > "$work/lean-audit.txt"
)
cmp "$package/lean-audit.txt" "$work/lean-audit.txt"
printf 'Recompiled the pinned Lean module and matched all sixteen axiom reports.\n'
