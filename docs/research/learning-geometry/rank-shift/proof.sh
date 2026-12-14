#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Rank.lean >audit.log || { cat audit.log; exit 1; }
cat audit.log
test "$(grep -c '^theorem ' Rank.lean)" -eq 15
test "$(wc -l <audit.log)" -eq 15
awk '/^theorem / { print "\047RankEdit."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' Rank.lean | cmp - audit.log
