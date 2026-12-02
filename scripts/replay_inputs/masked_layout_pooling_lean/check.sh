#!/bin/sh
set -eu
mathlib=$(CDPATH= cd -- "${1:?built Mathlib v4.23.0 checkout required}" && pwd)
lean=${2:?Lean 4.23.0 executable required}
py=${3:-python3}
lake=$(dirname "$lean")/lake
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
test "$(git -C "$mathlib" rev-parse HEAD)" = 37df177aaa770670452312393d4e84aaad56e7b6
case "$("$lean" --version)" in
    'Lean (version 4.23.0,'*) ;;
    *) exit 1 ;;
esac
paths=$(cd "$mathlib" && "$lake" env printenv LEAN_PATH)
cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c SHA256SUMS
else
    shasum -a 256 -c SHA256SUMS
fi
tmp=$(mktemp -d)
trap 'rm -f "$tmp/MaskedLayoutPooling.olean" "$tmp/MaskedB8Packing.olean" "$tmp/audit" "$tmp/fixture"; rmdir "$tmp"' EXIT
export LEAN_PATH="$tmp:$paths"
parent="$here/../masked_b8_packing_lean/MaskedB8Packing.lean"
if test ! -f "$parent"; then
    parent=${KAM_MASKED_B8_PARENT:?original E407 Lean module required}
fi
printf '%s  %s\n' e7009ba0be69276d9cc8397608c4632b6dc9f4682d5c9f103f95e766b48312e0 "$parent" | shasum -a 256 -c --quiet
(cd "$(dirname "$parent")" && "$lean" -DwarningAsError=true -o "$tmp/MaskedB8Packing.olean" "$(basename "$parent")")
"$lean" -DwarningAsError=true -o "$tmp/MaskedLayoutPooling.olean" MaskedLayoutPooling.lean
"$lean" -DwarningAsError=true AuditMaskedLayoutPooling.lean > "$tmp/audit"
cmp "$tmp/audit" lean-audit.txt
"$py" -B exact_fixture.py > "$tmp/fixture"
cmp "$tmp/fixture" exact-fixture.safe.json
"$py" -B audit_proof.py
