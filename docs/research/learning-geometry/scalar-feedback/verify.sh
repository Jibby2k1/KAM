#!/bin/sh
set -eu
cd "$(dirname "$0")"
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Feedback.lean >Feedback.log
test "$(grep -c '^theorem ' Feedback.lean)" -eq 6
test "$(wc -l <Feedback.log)" -eq 6
awk '/^theorem / { print "\047Feedback."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' Feedback.lean | cmp - Feedback.log
