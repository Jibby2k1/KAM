#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bin="${LEAN_BIN:-lean}"
"$bin" --version | grep -F 'version 4.23.0,'
work=$(mktemp -d "$PWD/.audit.XXXXXX")
trap 'rm -f "$work"/Potential.olean "$work"/Potential.log "$work"/Refine.log; rmdir "$work"' EXIT
export LEAN_PATH="$work:${LEAN_PATH:-}"
audit() {
  local name="$1"
  shift
  local log="$work/$name.log"
  if grep -E '(^|[[:space:]])(sorry|admit|axiom)([[:space:]]|$)' "$name.lean"; then exit 1; fi
  "$bin" -DwarningAsError=true "$@" "$name.lean" | tee "$log"
  if grep -vE "^'$name\.[a-z_]+' depends on axioms: \[propext(, Classical\.choice)?(, Quot\.sound)?\]$" "$log"; then exit 1; fi
  test "$(awk -v p="$name" '/^theorem / {print p "." $2}' "$name.lean" | LC_ALL=C sort)" = "$(cut -d"'" -f2 "$log" | LC_ALL=C sort)"
  echo "$name verified $(grep -c '^theorem ' "$name.lean") theorems"
}
audit Potential -o "$work/Potential.olean"
audit Refine
