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
for name in Bound Oracle Cancellation Gain Ray Information Binary; do
  if grep -E '(^|[^[:alnum:]_])(sorry|admit|axiom|sorryAx)([^[:alnum:]_]|$)' "$name.lean"; then exit 1; fi
  "$bin" -DwarningAsError=true -o "$work/$name.olean" "$name.lean" | tee "$work/$name.log"
  ns=Conditional
  if [[ "$name" = Bound ]]; then ns=Bound; fi
  if grep -vE "^'$ns\.[a-z_]+' (depends on axioms: \[propext(, Classical\.choice)?(, Quot\.sound)?\]|does not depend on any axioms)$" "$work/$name.log"; then exit 1; fi
  test "$(awk -v ns="$ns" '/^theorem / {print ns "." $2}' "$name.lean" | LC_ALL=C sort)" = "$(cut -d"'" -f2 "$work/$name.log" | LC_ALL=C sort)"
  n=$(grep -c '^theorem ' "$name.lean")
  total=$((total + n))
  echo "$name verified $n theorems"
done
test "$total" = 66
echo "Verified $total statements in total"
