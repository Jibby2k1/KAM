#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bin="${LEAN_BIN:-lean}"
"$bin" --version | grep -F 'version 4.23.0,'
if grep -En '(^|[^[:alnum:]_])(sorry|admit|axiom|sorryAx)([^[:alnum:]_]|$)' Reliability.lean; then exit 1; fi
log=$("$bin" -DwarningAsError=true Reliability.lean)
printf '%s\n' "$log"
if printf '%s\n' "$log" | grep -vE "^'Reliability\.[a-z_]+' depends on axioms: \[propext, Classical\.choice, Quot\.sound\]$"; then exit 1; fi
test "$(awk '/^theorem / {print "Reliability." $2}' Reliability.lean | LC_ALL=C sort)" = "$(printf '%s\n' "$log" | cut -d"'" -f2 | LC_ALL=C sort)"
test "$(grep -c '^theorem ' Reliability.lean)" -eq 7
echo 'Verified 7 statements'
