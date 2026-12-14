#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Tilt.lean >audit.log || { cat audit.log; exit 1; }
cat audit.log
test "$(grep -c '^theorem ' Tilt.lean)" -eq 17
test "$(wc -l <audit.log)" -eq 17
awk '/^theorem / { print "\047Tilt."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' Tilt.lean | cmp - audit.log
