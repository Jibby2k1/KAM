#!/bin/sh
set -eu
cd "$(dirname "$0")"
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Transport.lean >Transport.log
test "$(grep -c '^theorem ' Transport.lean)" -eq 17
test "$(wc -l <Transport.log)" -eq 17
awk '/^theorem / { print "\047Transport."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' Transport.lean | cmp - Transport.log
