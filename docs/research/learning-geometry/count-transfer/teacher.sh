#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Teacher.lean >teacher.log || { cat teacher.log; exit 1; }
cat teacher.log
test "$(grep -c '^theorem ' Teacher.lean)" -eq 8
test "$(wc -l <teacher.log)" -eq 8
awk '/^theorem / { print "\047Teacher."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' Teacher.lean | cmp - teacher.log
