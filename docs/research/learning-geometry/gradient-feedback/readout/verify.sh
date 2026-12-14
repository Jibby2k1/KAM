#!/bin/sh
set -eu
cd "$(dirname "$0")"
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Finite.lean >Finite.log
test "$(grep -c '^theorem ' Finite.lean)" -eq 13
test "$(wc -l <Finite.log)" -eq 13
awk '/^theorem / { print "\047FiniteEdit."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' Finite.lean | cmp - Finite.log
