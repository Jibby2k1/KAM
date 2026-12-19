#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
bin="${LEAN_BIN:-lean}"
"$bin" --version | grep -F 'version 4.23.0,'
work=$(mktemp -d "$PWD/.audit.XXXXXX")
trap 'rm -f "$work"/*.olean "$work"/*.log; rmdir "$work"' EXIT
export LEAN_PATH="$work:${LEAN_PATH:-}"
for name in Tilt Excess Motion Curvature Attainment; do
 if grep -E '(^|[[:space:]])(sorry|admit|axiom|sorryAx)([[:space:]]|$)' "$name.lean"; then exit 1; fi
 "$bin" -DwarningAsError=true -o "$work/$name.olean" "$name.lean" | tee "$work/$name.log"
 if grep -vE "^'Calibration\.[a-z_]+' depends on axioms: \[propext(, Classical\.choice)?(, Quot\.sound)?\]$" "$work/$name.log"; then exit 1; fi
 test "$(awk '/^theorem / {print "Calibration." $2}' "$name.lean" | LC_ALL=C sort)" = "$(cut -d"'" -f2 "$work/$name.log" | LC_ALL=C sort)"
 echo "$name verified $(grep -c '^theorem ' "$name.lean") theorems"
done
test "$(grep -c '^theorem ' Tilt.lean)" = 14
test "$(grep -c '^theorem ' Excess.lean)" = 13
test "$(grep -c '^theorem ' Motion.lean)" = 10
test "$(grep -c '^theorem ' Curvature.lean)" = 9
test "$(grep -c '^theorem ' Attainment.lean)" = 9
echo "Verified 55 statements in total"
