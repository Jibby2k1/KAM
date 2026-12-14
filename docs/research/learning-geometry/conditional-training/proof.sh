#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Proper.lean >proof.log || { cat proof.log; exit 1; }
cat proof.log
n=$(grep -c '^theorem ' Proper.lean)
test "$n" -eq 12
test "$(wc -l < proof.log)" -eq "$n"
test "$(grep -cE 'depends on axioms: \[propext(, Classical.choice)?, Quot.sound\]|does not depend on any axioms' proof.log)" -eq "$n"
