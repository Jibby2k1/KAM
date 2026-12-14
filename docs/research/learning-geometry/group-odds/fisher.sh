#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true GroupFisher.lean >fisher-audit.log || { cat fisher-audit.log; exit 1; }
cat fisher-audit.log
test "$(grep -c '^theorem ' GroupFisher.lean)" -eq 23
test "$(wc -l <fisher-audit.log)" -eq 23
awk '/^theorem / { print "\047GroupFisher."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' GroupFisher.lean | cmp - fisher-audit.log
