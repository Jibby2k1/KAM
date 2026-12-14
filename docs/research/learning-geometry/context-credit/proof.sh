#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Credit.lean >audit.log || { cat audit.log; exit 1; }
cat audit.log
test "$(grep -c '^theorem ' Credit.lean)" -eq 10
test "$(wc -l <audit.log)" -eq 10
awk '/^theorem / { print "\047EditCredit."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' Credit.lean | cmp - audit.log
