#!/bin/sh
set -eu
cd "$(dirname "$0")"
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Angle.lean >Angle.log
test "$(grep -c '^theorem ' Angle.lean)" -eq 12
test "$(wc -l <Angle.log)" -eq 12
awk '/^theorem / { print "\047Angle."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' Angle.lean | cmp - Angle.log
