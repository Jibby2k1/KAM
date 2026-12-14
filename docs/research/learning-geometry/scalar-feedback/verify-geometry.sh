#!/bin/sh
set -eu
cd "$(dirname "$0")"
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Orthogonal.lean >Orthogonal.log
test "$(grep -c '^theorem ' Orthogonal.lean)" -eq 7
test "$(wc -l <Orthogonal.log)" -eq 7
awk '/^theorem / { print "\047Orthogonal."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' Orthogonal.lean | cmp - Orthogonal.log
