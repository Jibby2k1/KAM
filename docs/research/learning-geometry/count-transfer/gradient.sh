#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Gradient.lean >gradient.log || { cat gradient.log; exit 1; }
cat gradient.log
test "$(grep -c '^theorem ' Gradient.lean)" -eq 12
test "$(wc -l <gradient.log)" -eq 12
awk '/^theorem / { print "\047MixGradient."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' Gradient.lean | cmp - gradient.log
