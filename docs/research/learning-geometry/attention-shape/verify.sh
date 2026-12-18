#!/usr/bin/env bash
# In a Lean 4.23.0 Mathlib environment use LEAN_BIN=lean lake env bash verify.sh
set -euo pipefail
cd "$(dirname "$0")"
bin="${LEAN_BIN:-lean}"
build=$(mktemp -d "$PWD/.build.XXXXXX")
export LEAN_PATH="$build:${LEAN_PATH:-}"
trap 'rm -f "$build"/{Transport,Hinge,Fisher,Spline}.{lean,olean,log}; rmdir "$build"' EXIT
cp Transport.lean Hinge.lean Fisher.lean Spline.lean "$build"
"$bin" --version |grep -F 'version 4.23.0,'
(
  cd "$build"
  for file in Transport Hinge Fisher Spline; do
    "$bin" -DwarningAsError=true -o "$file.olean" "$file.lean" | tee "$file.log"
    if grep -vE "^'${file}\.[a-z_]+' depends on axioms: \[propext, Classical.choice, Quot.sound\]$" "$file.log"; then exit 1; fi
    test "$(awk -v f="$file" '/^theorem / {print f "." $2}' "$file.lean" | LC_ALL=C sort)" = "$(cut -d"'" -f2 "$file.log" | LC_ALL=C sort)"
    if grep -E '(^|[[:space:]])(sorry|admit|axiom)([[:space:]]|$)' "$file.lean"; then exit 1; fi
    echo "$file verified $(grep -c '^theorem ' "$file.lean") theorems"
  done
)
