#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Repeat.lean >audit.log || { cat audit.log; exit 1; }
cat audit.log
test "$(grep -c '^theorem ' Repeat.lean)" -eq 15
test "$(wc -l <audit.log)" -eq 15
awk '/^theorem / { print "\047RepeatLaw."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' Repeat.lean | cmp - audit.log
