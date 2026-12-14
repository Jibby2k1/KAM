#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Odds.lean >audit.log || { cat audit.log; exit 1; }
cat audit.log
test "$(grep -c '^theorem ' Odds.lean)" -eq 33
test "$(wc -l <audit.log)" -eq 33
awk '/^theorem / { print "\047GroupOdds."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' Odds.lean | cmp - audit.log
