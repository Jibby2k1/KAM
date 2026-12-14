#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Temperature.lean >audit.log || { cat audit.log; exit 1; }
cat audit.log
test "$(grep -c '^theorem ' Temperature.lean)" -eq 31
test "$(wc -l <audit.log)" -eq 31
awk '/^theorem / { print "\047Temp."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' Temperature.lean | cmp - audit.log
