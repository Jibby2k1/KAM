#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true History.lean >audit.log || { cat audit.log; exit 1; }
cat audit.log
test "$(grep -c '^theorem ' History.lean)" -eq 12
test "$(wc -l <audit.log)" -eq 12
awk '/^theorem / { a = "propext, Quot.sound"; if ($2=="clipped") a="Quot.sound"; if ($2=="lateFlag") a="propext, Classical.choice, Quot.sound"; print "\047History."$2"\047 depends on axioms: ["a"]" }' History.lean | cmp - audit.log
