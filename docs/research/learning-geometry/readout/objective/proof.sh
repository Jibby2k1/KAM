#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bin="${LEAN_BIN:-lean}"
"$bin" --version | grep -F 'version 4.23.0,'
if grep -En '(^|[^[:alnum:]_])(sorry|admit|axiom|sorryAx|native_decide|set_option)([^[:alnum:]_]|$)' Credit.lean; then exit 1; fi
log=$(mktemp "$PWD/.credit.XXXXXX")
trap 'rm -f "$log"' EXIT
"$bin" -DwarningAsError=true Credit.lean | tee "$log"
if grep -vE "^'Credit\.[a-z_]+' (depends on axioms: \[propext(, Classical\.choice)?(, Quot\.sound)?\]|does not depend on any axioms)$" "$log"; then exit 1; fi
test "$(awk '/^theorem / {print "Credit." $2}' Credit.lean | LC_ALL=C sort)" = "$(cut -d"'" -f2 "$log" | LC_ALL=C sort)"
test "$(grep -c '^theorem ' Credit.lean)" = 12
echo 'Verified 12 statements in total'
