#!/bin/sh
set -eu
cd "$(dirname "$0")"
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Project.lean >Project.log
test "$(grep -c '^theorem ' Project.lean)" -eq 20
test "$(wc -l <Project.log)" -eq 20
awk '/^theorem / { print "\047Transfer."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' Project.lean | cmp - Project.log
