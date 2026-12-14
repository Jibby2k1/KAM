#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -f ./env.sh ]; then . ./env.sh; else lean --version | grep -F "version 4.23.0,"; fi
lean -DwarningAsError=true ConstrainedOdds.lean >audit.log || { cat audit.log; exit 1; }
cat audit.log
test "$(grep -c '^theorem ' ConstrainedOdds.lean)" -eq 17
test "$(wc -l <audit.log)" -eq 17
awk '/^theorem / { print "\047ConstrainedOdds."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' ConstrainedOdds.lean | cmp - audit.log
