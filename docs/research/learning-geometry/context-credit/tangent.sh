#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Tangent.lean >tangent.log || { cat tangent.log; exit 1; }
cat tangent.log
test "$(grep -c '^theorem ' Tangent.lean)" -eq 6
test "$(wc -l <tangent.log)" -eq 6
awk '/^theorem / { print "\047ScalarEdit."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' Tangent.lean | cmp - tangent.log
