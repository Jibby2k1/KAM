#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
lean --version | grep -F 'version 4.23.0,'
shasum -a 256 KeyCost.lean PairMargin.lean
export LEAN_PATH=".:$LEAN_PATH"
lean -DwarningAsError=true -o KeyCost.olean KeyCost.lean >base.log || { cat base.log; exit 1; }
lean -DwarningAsError=true PairMargin.lean >audit.log || { cat audit.log; exit 1; }
cat audit.log
audit() {
 n=$(grep -c '^theorem ' "$1")
 test "$(wc -l < "$2")" -eq "$n"
 test "$(grep -cF 'depends on axioms: [propext, Classical.choice, Quot.sound]' "$2")" -eq "$n"
}
audit KeyCost.lean base.log
audit PairMargin.lean audit.log
