#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
lean --version | grep -F 'version 4.23.0,'
lean -DwarningAsError=true Restore.lean >audit.log || { cat audit.log; exit 1; }
cat audit.log
n=$(grep -c '^theorem ' Restore.lean)
test "$n" -eq 14
test "$(wc -l < audit.log)" -eq "$n"
test "$(grep -cE 'depends on axioms: \[propext(, Classical.choice)?, Quot.sound\]|does not depend on any axioms' audit.log)" -eq "$n"
lean -DwarningAsError=true Radius.lean >radius.log || { cat radius.log; exit 1; }
cat radius.log
test "$(wc -l < radius.log)" -eq 6
test "$(grep -cE 'depends on axioms: \[propext(, Classical.choice)?, Quot.sound\]|does not depend on any axioms' radius.log)" -eq 6
