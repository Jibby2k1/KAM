#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
bin="${LEAN_BIN:-lean}"
"$bin" --version | grep -F 'version 4.23.0,'
work=$(mktemp -d "$PWD/.audit.XXXXXX")
trap 'rm -f "$work"/*.olean "$work"/*.log; rmdir "$work"' EXIT
export LEAN_PATH="$work:${LEAN_PATH:-}"
for name in Average Donor Variance Example; do
 case "$name" in
  Average) ns=Routing. ;;
  Example) ns=Donor.Example. ;;
  *) ns=Donor. ;;
 esac
 if grep -E '(^|[[:space:]])(sorry|admit|axiom|sorryAx)([[:space:]]|$)' "$name.lean"; then exit 1; fi
 "$bin" -DwarningAsError=true -o "$work/$name.olean" "$name.lean" | tee "$work/$name.log"
 if grep -vE "^'(Routing|Donor)\.(Example\.)?[a-z_]+' depends on axioms: \[propext(, Classical\.choice)?(, Quot\.sound)?\]$" "$work/$name.log"; then exit 1; fi
 test "$(awk -v p="$ns" '/^theorem / {print p $2}' "$name.lean" | LC_ALL=C sort)" = "$(cut -d"'" -f2 "$work/$name.log" | LC_ALL=C sort)"
 echo "$name verified $(grep -c '^theorem ' "$name.lean") theorems"
done
