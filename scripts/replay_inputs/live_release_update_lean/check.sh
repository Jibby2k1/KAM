#!/bin/sh
set -eu
mathlib=${1:?pinned Mathlib checkout required}
lean=${2:?Lean executable required}
lake=${3:?Lake executable required}
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
test "$(git -C "$mathlib" rev-parse HEAD)" = "37df177aaa770670452312393d4e84aaad56e7b6"
case "$("$lean" --version)" in
    "Lean (version 4.23.0,"*) ;;
    *) printf '%s\n' 'Lean 4.23.0 required.' >&2; exit 1 ;;
esac
lean_libraries=$(cd "$mathlib" && "$lake" env printenv LEAN_PATH)
scratch=$(mktemp -d)
trap 'rm -r "$scratch"' EXIT HUP INT TERM
cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c SHA256SUMS
else
    shasum -a 256 -c SHA256SUMS
fi
LEAN_PATH="$scratch:$lean_libraries" "$lean" -DwarningAsError=true -o "$scratch/LiveReleaseUpdate.olean" LiveReleaseUpdate.lean
LEAN_PATH="$scratch:$lean_libraries" "$lean" -DwarningAsError=true AuditLiveReleaseUpdate.lean > "$scratch/audit"
cmp "$scratch/audit" lean-audit.txt
test "$(awk '$1 == "theorem" { n++ } END { print n }' LiveReleaseUpdate.lean)" = 12
test "$(grep -c '^.KAM.LiveReleaseUpdate\.' "$scratch/audit")" = 12
printf '%s\n' 'Recompiled atomic release indexing and matched all 12 standard-axiom entries.'
