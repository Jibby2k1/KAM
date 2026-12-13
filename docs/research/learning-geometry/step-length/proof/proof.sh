#!/bin/sh
set -eu
cd "$(dirname "$0")"
lean --version | grep -F 'version 4.23.0,'
shasum -a 256 Crossing.lean
log=$(mktemp "$PWD/.proof.XXXXXX")
trap 'rm -f "$log"' EXIT
lean -DwarningAsError=true Crossing.lean > "$log" || { cat "$log"; exit 1; }
cat "$log"
names=$(awk '/^theorem /{print $2}' Crossing.lean)
test "$(echo "$names"|wc -l)" -eq 12
test "$(wc -l < "$log")" -eq 12
for n in $names;do
  grep -Fqx "'Length.$n' depends on axioms: [propext, Classical.choice, Quot.sound]" "$log"
done
echo 'All 12 statements passed with warnings as errors and only the three standard axioms.'
