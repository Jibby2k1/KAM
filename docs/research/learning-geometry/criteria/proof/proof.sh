#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
bin="${LEAN_BIN:-lean}"
"$bin" --version | grep -F 'version 4.23.0,'
work=$(mktemp -d "$PWD/.audit.XXXXXX")
trap 'rm -f "$work"/*.lean "$work"/*.olean "$work"/*.log; rmdir "$work"' EXIT
export LEAN_PATH="$work:${LEAN_PATH:-}"
cp Singleton.lean Potential.lean Reversal.lean "$work/"
cd "$work"
total=0
for name in Singleton Potential Reversal; do
  if grep -E '(^|[^[:alnum:]_])(sorry|admit|axiom|sorryAx|native_decide|set_option)([^[:alnum:]_]|$)' "$name.lean"; then exit 1; fi
  "$bin" -j1 -DwarningAsError=true -o "$name.olean" "$name.lean" | tee "$name.log"
  case "$name" in
    Singleton) ns=Singleton ;;
    Potential) ns=ErrorLaw ;;
    Reversal) ns=Witness ;;
  esac
  if grep -vE "^'${ns}\.[a-z_]+' (depends on axioms: \[propext(, Classical\.choice)?(, Quot\.sound)?\]|does not depend on any axioms)$" "$name.log"; then exit 1; fi
  test "$(awk -v ns="$ns" '/^theorem / {print ns "." $2}' "$name.lean" | LC_ALL=C sort)" = "$(cut -d"'" -f2 "$name.log" | LC_ALL=C sort)"
  n=$(grep -c '^theorem ' "$name.lean")
  total=$((total + n))
  echo "$name verified $n theorems"
done
test "$total" = 22
echo "Verified $total new statements"
