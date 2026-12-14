#!/bin/sh
set -eu
cd "$(dirname "$0")"
lean --version | grep -F 'version 4.23.0,'
for name in Rotation Adam Gain Moments;do
 lean -DwarningAsError=true "$name.lean" >"$name.log"
 grep '^#print axioms ' "$name.lean" | awk '{ print "\047"$3"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' |cmp - "$name.log"
done
test "$(wc -l <Rotation.log)" -eq 7
test "$(wc -l <Adam.log)" -eq 3
test "$(wc -l <Gain.log)" -eq 5
test "$(wc -l <Moments.log)" -eq 7
