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
trap 'rm -f "$tmp/SelectiveRetrievalFrontier.olean" "$tmp/ObservationRefinement.olean" "$tmp/audit" "$tmp/fixture"; rmdir "$tmp"' EXIT
export LEAN_PATH="$tmp:$paths"
for module in SelectiveRetrievalFrontier ObservationRefinement; do
    "$lean" -DwarningAsError=true -o "$tmp/$module.olean" "$module.lean"
done
"$lean" -DwarningAsError=true AuditSelectiveRetrieval.lean > "$tmp/audit"
cmp "$tmp/audit" lean-audit.txt
"$py" -B exact_fixture.py > "$tmp/fixture"
cmp "$tmp/fixture" exact-fixture.safe.json
"$py" -B audit_proof.py
