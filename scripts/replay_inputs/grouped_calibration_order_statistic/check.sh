#!/bin/sh
# Rebuild the grouped order-statistic proof with its published rank dependency.
set -eu
if [ "$#" -ne 3 ]; then
    printf 'usage: %s MATHLIB_DIR LEAN_BIN LAKE_BIN\n' "$0" >&2
    exit 2
fi
mathlib=$1
lean=$2
lake=$3
package=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
case "$("$lean" --version)" in
    *"version 4.23.0,"*"commit 50aaf682e9b74ab92880292a25c68baa1cc81c87,"*) ;;
    *) printf 'Unexpected Lean toolchain.\n' >&2; exit 1 ;;
esac
[ "$(git -C "$mathlib" rev-parse HEAD)" = 37df177aaa770670452312393d4e84aaad56e7b6 ]
(cd "$package" && shasum -a 256 -c SHA256SUMS)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cp "$package/../../../docs/research/CalibrationRank.lean" \
   "$package/GroupedCalibrationOrderStatistic.lean" "$package/AuditGroupedCalibrationOrderStatistic.lean" "$work/"
(
    cd "$mathlib"
    export LEAN_PATH="$work"
    for module in CalibrationRank GroupedCalibrationOrderStatistic; do
        "$lake" env "$lean" -DwarningAsError=true --root="$work" \
          -o "$work/$module.olean" "$work/$module.lean"
    done
    "$lake" env "$lean" -DwarningAsError=true --root="$work" \
      "$work/AuditGroupedCalibrationOrderStatistic.lean" > "$work/lean-audit.txt"
)
cmp "$package/lean-audit.txt" "$work/lean-audit.txt"
printf 'Recompiled the two pinned Lean modules and matched the ten-theorem audit.\n'
