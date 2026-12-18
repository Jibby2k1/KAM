#!/usr/bin/env bash
# Use LEAN_BIN=lean lake env bash proof.sh with Mathlib v4.23.0 on another host.
set -euo pipefail
cd "$(dirname "$0")"
bin="${LEAN_BIN:-lean}"
log=$(mktemp "$PWD/.audit.XXXXXX")
trap 'rm -f "$log"' EXIT
"$bin" --version | grep -F 'version 4.23.0,'
"$bin" -DwarningAsError=true Calibration.lean | tee "$log"
if grep -vE "^'Calibration\.[a-z_]+' depends on axioms: \[propext, Classical.choice, Quot.sound\]$" "$log"; then exit 1; fi
test "$(awk '/^theorem / {print "Calibration." $2}' Calibration.lean | LC_ALL=C sort)" = "$(cut -d"'" -f2 "$log" | LC_ALL=C sort)"
if grep -E '(^|[[:space:]])(sorry|admit|axiom)([[:space:]]|$)' Calibration.lean; then exit 1; fi
echo "Calibration verified $(grep -c '^theorem ' Calibration.lean) theorems"
