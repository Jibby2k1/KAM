#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Fisher.lean >fisher.log || { cat fisher.log; exit 1; }
cat fisher.log
test "$(grep -c '^theorem ' Fisher.lean)" -eq 19
test "$(wc -l <fisher.log)" -eq 19
awk '/^theorem / { print "\047FisherEdit."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' Fisher.lean | cmp - fisher.log
