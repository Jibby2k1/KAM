#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Absent.lean >audit.log || { cat audit.log; exit 1; }
cat audit.log
test "$(wc -l < audit.log)" -eq 7
test "$(grep -cE 'depends on axioms: \[propext(, Classical.choice)?, Quot.sound\]|does not depend on any axioms' audit.log)" -eq 7
