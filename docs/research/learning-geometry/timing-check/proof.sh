#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Timing.lean >audit.log || { cat audit.log; exit 1; }
cat audit.log
test "$(grep -c '^theorem ' Timing.lean)" -eq 8
test "$(wc -l <audit.log)" -eq 8
awk '/^theorem / { print "\047Timing."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' Timing.lean | cmp - audit.log
