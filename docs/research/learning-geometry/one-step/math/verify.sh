#!/bin/sh
set -eu
cd "$(dirname "$0")"
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Step.lean >Step.log
test "$(grep -c '^theorem ' Step.lean)" -eq 11
test "$(wc -l <Step.log)" -eq 11
awk '/^theorem / { print "\047CausalStep."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' Step.lean | cmp - Step.log
