#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Span.lean >audit.log || { cat audit.log; exit 1; }
cat audit.log
test "$(grep -c '^theorem ' Span.lean)" -eq 18
test "$(wc -l <audit.log)" -eq 18
awk '/^theorem / { print "\047OutputSpan."$2"\047 depends on axioms: [propext, Classical.choice, Quot.sound]" }' Span.lean | cmp - audit.log
