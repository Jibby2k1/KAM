#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
base="${1:-..}"
bin="${LEAN_BIN:-lean}"
"$bin" --version | grep -F 'version 4.23.0,'
work=$(mktemp -d "$PWD/.audit.XXXXXX")
trap 'rm -f "$work"/*.lean "$work"/*.olean "$work"/*.log; rmdir "$work"' EXIT
cp "$base/GibbsRow.lean" "$base/Certificate.lean" "$base/Restriction.lean" Sharing.lean "$work/"
export LEAN_PATH="$work:${LEAN_PATH:-}"
(
  cd "$work"
  for name in GibbsRow Certificate Restriction Sharing; do
    ns=Coupled
    if [ "$name" = Sharing ]; then ns=Sharing; fi
    if grep -E '(^|[[:space:]])(sorry|admit|axiom|sorryAx)([[:space:]]|$)' "$name.lean"; then exit 1; fi
    "$bin" -DwarningAsError=true -o "$name.olean" "$name.lean" | tee "$name.log"
    if grep -vE "^'${ns}\.[a-z_]+' depends on axioms: \[propext(, Classical\.choice)?(, Quot\.sound)?\]$" "$name.log"; then exit 1; fi
    test "$(awk -v p="$ns" '/^theorem / {print p "." $2}' "$name.lean" | LC_ALL=C sort)" = "$(cut -d"'" -f2 "$name.log" | LC_ALL=C sort)"
    echo "$name verified $(grep -c '^theorem ' "$name.lean") theorems"
  done
  test "$(grep -c '^theorem ' Sharing.lean)" = 12
  test "$(grep -h '^theorem ' GibbsRow.lean Certificate.lean Restriction.lean | grep -c '^theorem ')" = 32
)
