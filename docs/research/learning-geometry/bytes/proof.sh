#!/usr/bin/env bash
# Run from a Lean 4.23.0 environment with the matching Mathlib.
set -euo pipefail
cd "$(dirname "$0")"
bin="${LEAN_BIN:-lean}"
log=$(mktemp "$PWD/.audit.XXXXXX")
trap 'rm -f "$log"' EXIT
"$bin" --version | grep -F 'version 4.23.0,'
for ns in Bucket Crossing; do
  "$bin" -DwarningAsError=true "$ns.lean" | tee "$log"
  if grep -vE "^'$ns\.[a-z_]+' depends on axioms: \[propext(, Classical\.choice)?(, Quot\.sound)?\]$" "$log"; then exit 1; fi
  test "$(awk -v ns="$ns" '/^theorem / {print ns "." $2}' "$ns.lean" | LC_ALL=C sort)" = "$(cut -d"'" -f2 "$log" | LC_ALL=C sort)"
  if grep -E '(^|[[:space:]])(sorry|admit|axiom)([[:space:]]|$)' "$ns.lean"; then exit 1; fi
  echo "$ns verified $(grep -c '^theorem ' "$ns.lean") theorems"
done
