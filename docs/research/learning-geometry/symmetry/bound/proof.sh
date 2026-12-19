#!/usr/bin/env bash
# Run in an existing Lean 4.23.0 environment with built Mathlib v4.23.0.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
bin="${LEAN_BIN:-lean}"
"$bin" --version | grep -Fq 'version 4.23.0,'
echo "Lean 4.23.0 with warnings treated as errors"
work=$(mktemp -d "${TMPDIR:-/tmp}/finite-bound.XXXXXX")
trap 'rm -f "$work/log" "$work/expected" "$work/actual"; rmdir "$work"' EXIT
if grep -E '(^|[^[:alnum:]_])(sorry|admit|axiom|sorryAx)([^[:alnum:]_]|$)' Bound.lean; then
  exit 1
fi
"$bin" -DwarningAsError=true Bound.lean 2>&1 | tee "$work/log"
if grep -vE "^'Bound\.[a-z_]+' depends on axioms: \[propext, Classical\.choice, Quot\.sound\]$" "$work/log"; then
  exit 1
fi
awk '/^theorem / {print "Bound." $2}' Bound.lean | LC_ALL=C sort > "$work/expected"
cut -d"'" -f2 "$work/log" | LC_ALL=C sort > "$work/actual"
cmp "$work/expected" "$work/actual"
test "$(grep -c '^theorem ' Bound.lean)" = 21
echo "Verified 21 theorems and their axiom reports"
