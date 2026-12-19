#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bin="${LEAN_BIN:-lean}"
"$bin" --version | grep -F 'version 4.23.0,'
if grep -En '(^|[^[:alnum:]_])(sorry|admit|axiom|sorryAx)([^[:alnum:]_]|$)' Mixture.lean; then exit 1; fi
log=$("$bin" -DwarningAsError=true Mixture.lean)
printf '%s\n' "$log"
if printf '%s\n' "$log" | grep -vE "^'Memory\.[a-z_]+' depends on axioms: \[propext, Classical\.choice, Quot\.sound\]$"; then exit 1; fi
test "$(awk '/^theorem / {print "Memory." $2}' Mixture.lean | LC_ALL=C sort)" = "$(printf '%s\n' "$log" | cut -d"'" -f2 | LC_ALL=C sort)"
test "$(grep -c '^theorem ' Mixture.lean)" -eq 7
echo 'Verified 7 statements'
