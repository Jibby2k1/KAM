#!/bin/sh
set -eu
cd "$(dirname "$0")"
version="$(lean --version)"
echo "$version"
case "$version" in
  *"version 4.23.0,"*) ;;
  *) echo "Lean 4.23.0 required" >&2; exit 1;;
esac
result="$(lean -DwarningAsError=true Clock.lean 2>&1)" || { echo "$result"; exit 1; }
printf '%s\n' "$result"
expected="$(awk '/^theorem /{ print $2 }' Clock.lean)"
test "$(printf '%s\n' "$expected" | wc -l)" -eq 19
test "$(printf '%s\n' "$result" | wc -l)" -eq 19
for name in $expected; do
  printf '%s\n' "$result" | grep -Fqx "'AdamClock.$name' depends on axioms: [propext, Classical.choice, Quot.sound]"
done
echo "Strict compiler and per-theorem axiom checks passed for all 19 statements."
