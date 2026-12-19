#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
bin="${LEAN_BIN:-lean}"
"$bin" --version | grep -F 'version 4.23.0,'
work=$(mktemp -d "$PWD/.audit.XXXXXX")
trap 'rm -f "$work"/*.olean "$work"/*.log; rmdir "$work"' EXIT
export LEAN_PATH="$work:${LEAN_PATH:-}"
total=0
for unit in Reader Interior Direction Shrinkage; do
  if grep -En '(^|[^[:alnum:]_])(sorry|admit|axiom|sorryAx|unsafe|native_decide)([^[:alnum:]_]|$)' "$unit.lean"; then exit 1; fi
  "$bin" -DwarningAsError=true -o "$work/$unit.olean" "$unit.lean" | tee "$work/$unit.log"
  if grep -vE "^'Restore\.[a-z_]+' (depends on axioms: \[propext(, Classical\.choice)?(, Quot\.sound)?\]|does not depend on any axioms)$" "$work/$unit.log"; then exit 1; fi
  test "$(awk '/^theorem / {print "Restore." $2}' "$unit.lean" | LC_ALL=C sort)" = "$(cut -d"'" -f2 "$work/$unit.log" | LC_ALL=C sort)"
  total=$((total + $(grep -c '^theorem ' "$unit.lean")))
done
echo "Verified $total statements in total"
