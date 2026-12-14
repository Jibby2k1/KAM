#!/bin/sh
set -eu
cd "$(dirname "$0")"
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Delay.lean >Delay.log
test "$(grep -c '^theorem ' Delay.lean)" -eq 18
test "$(wc -l <Delay.log)" -eq 18
awk '/^theorem / { print "\047Delay."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' Delay.lean | cmp - Delay.log
