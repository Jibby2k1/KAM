#!/usr/bin/env bash
# Use Lean 4.23.0 with the compiled Mathlib v4.23.0 libraries on LEAN_PATH.
set -euo pipefail
cd "$(dirname "$0")"
bin="${LEAN_BIN:-lean}"
"$bin" --version | grep -F 'version 4.23.0,'
if grep -E '(^|[[:space:]])(sorry|admit|axiom|sorryAx)([[:space:]]|$)' Slope.lean; then exit 1; fi
output=$("$bin" -DwarningAsError=true Slope.lean)
printf '%s\n' "$output"
if printf '%s\n' "$output" | grep -vE "^'ErrorGeometry\\.[a-z_]+' depends on axioms: \\[propext, Classical\\.choice, Quot\\.sound\\]$"; then exit 1; fi
names=$(awk '/^theorem / {print "ErrorGeometry." $2}' Slope.lean | LC_ALL=C sort)
test "$(grep -c '^theorem ' Slope.lean)" = 7
test "$(printf '%s\n' "$output" | cut -d"'" -f2 | LC_ALL=C sort)" = "$names"
echo "Slope verified 7 theorems"
