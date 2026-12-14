#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Split.lean >audit.log || { cat audit.log; exit 1; }
cat audit.log
test "$(grep -c '^theorem ' Split.lean)" -eq 11
test "$(wc -l <audit.log)" -eq 11
awk '/^theorem / { print "\047SplitScore."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' Split.lean | cmp - audit.log
