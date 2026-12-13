#!/bin/sh
set -eu
cd "$(dirname "$0")"
lean --version | grep -F 'version 4.23.0,'
cache=$(mktemp -d "$PWD/.audit.XXXXXX")
trap 'rm -f "$cache"/Anchor.olean* "$cache"/Link.olean* "$cache"/Anchor.ir "$cache"/Link.ir "$cache"/*.log; rmdir "$cache"' EXIT
export LEAN_PATH="$cache:${LEAN_PATH:-}"
base=../training-reference/anchor/proof
link=../partner
shasum -a256 "$base/Anchor.lean" "$link/Link.lean" Second.lean General.lean
lean -DwarningAsError=true -R "$base" -o "$cache/Anchor.olean" "$base/Anchor.lean" > "$cache/anchor.log" || { cat "$cache/anchor.log"; exit 1; }
lean -DwarningAsError=true -R "$link" -o "$cache/Link.olean" "$link/Link.lean" > "$cache/link.log" || { cat "$cache/link.log"; exit 1; }
for file in Second General; do
  lean -DwarningAsError=true "$file.lean" >"$cache/$file.log" || { cat "$cache/$file.log"; exit 1; }
  cat "$cache/$file.log"
  names="$(awk '/^theorem /{print $2}' "$file.lean")"
  expected=9
  if [ "$file" = General ];then expected=14;fi
  test "$(printf '%s\n' "$names"|wc -l)" -eq "$expected"
  test "$(wc -l <"$cache/$file.log")" -eq "$expected"
  for n in $names; do
    grep -Fqx "'Anchor$file.$n' depends on axioms: [propext, Classical.choice, Quot.sound]" "$cache/$file.log"
  done
done
if grep -F 'sorryAx' "$cache"/*.log; then exit 1; fi
echo 'All 23 statements compiled with warnings as errors and passed the axiom audit.'
result="$(lean -DwarningAsError=true Weights.lean 2>&1)" || { echo "$result"; exit 1; }
printf '%s\n' "$result"
expected="$(awk '/^theorem /{ print $2 }' Weights.lean)"
test "$(printf '%s\n' "$expected" | wc -l)" -eq 27
test "$(printf '%s\n' "$result" | wc -l)" -eq 27
for name in $expected; do
  printf '%s\n' "$result" | grep -Fqx "'AnchorWeights.$name' depends on axioms: [propext, Classical.choice, Quot.sound]"
done
echo "Strict compiler and per-theorem axiom checks passed for all 27 statements."
