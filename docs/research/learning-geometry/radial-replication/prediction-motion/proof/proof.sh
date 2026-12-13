#!/bin/sh
set -eu
cd "$(dirname "$0")"
version="$(lean --version)"
echo "$version"
case "$version" in
  *"version 4.23.0,"*) ;;
  *) echo "Lean 4.23.0 required" >&2; exit 1;;
esac
if [ -n "${mathlib:-}" ]; then
    tag="$(git -C "$mathlib/.." describe --tags --exact-match HEAD)"
    echo "Mathlib $tag"
    test "$tag" = v4.23.0
fi
result="$(lean -DwarningAsError=true FunctionStep.lean 2>&1)" || { echo "$result"; exit 1; }
printf '%s\n' "$result"
expected="$(awk '/^theorem /{ print $2 }' FunctionStep.lean)"
test "$(printf '%s\n' "$expected" | wc -l)" -eq 28
test "$(printf '%s\n' "$result" | wc -l)" -eq 28
for name in $expected; do
  printf '%s\n' "$result" | grep -Fqx "'FunctionStep.$name' depends on axioms: [propext, Classical.choice, Quot.sound]"
done
echo "Strict compiler and per-theorem axiom checks passed for all 28 statements."
