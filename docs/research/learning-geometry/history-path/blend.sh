#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Blend.lean >blend.log || { cat blend.log; exit 1; }
cat blend.log
test "$(grep -c '^theorem ' Blend.lean)" -eq 15
test "$(wc -l <blend.log)" -eq 15
awk '/^theorem / { print "\047Blend."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' Blend.lean | cmp - blend.log
