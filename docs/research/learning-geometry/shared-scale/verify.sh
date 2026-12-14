#!/bin/sh
set -eu
cd "$(dirname "$0")"
lean --version | grep -F 'version 4.23.0,'
for spec in RankBudget:5 Scale:9 Reversal:2; do
  name=${spec%:*}
  n=${spec#*:}
  test "$(grep -c '^theorem ' "$name.lean")" -eq "$n"
  out=$(lean -DwarningAsError=true "$name.lean")
  printf '%s\n' "$out" | cmp - "$name.log"
  awk -v prefix="$name" '/^theorem / { print "\047"prefix"."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' "$name.lean" | cmp - "$name.log"
done
