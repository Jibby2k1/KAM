#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
base="${1:-.}"
shuffle="${2:-../null}"
bin="${LEAN_BIN:-lean}"
"$bin" --version | grep -F 'version 4.23.0,'
work=$(mktemp -d "$PWD/.audit.XXXXXX")
trap 'rm -f "$work"/*.lean "$work"/*.olean "$work"/*.log; rmdir "$work"' EXIT
cp "$base/GibbsRow.lean" "$shuffle/Distinct.lean" "$shuffle/Shuffle.lean" ScoreCorrection.lean Donor.lean "$work/"
export LEAN_PATH="$work:${LEAN_PATH:-}"
(
  cd "$work"
  for name in GibbsRow Distinct Shuffle ScoreCorrection Donor; do
    case "$name" in
      GibbsRow) ns=Coupled ;;
      Distinct|Shuffle) ns=ResidualNull ;;
      *) ns=ScoreCorrection ;;
    esac
    if grep -E '(^|[[:space:]])(sorry|admit|axiom|sorryAx)([[:space:]]|$)' "$name.lean"; then exit 1; fi
    "$bin" -DwarningAsError=true -o "$name.olean" "$name.lean" | tee "$work/$name.log"
    if grep -vE "^'${ns}\.[a-z_]+' depends on axioms: \[propext(, Classical\.choice)?(, Quot\.sound)?\]$" "$name.log"; then exit 1; fi
    test "$(awk -v p="$ns" '/^theorem / {print p "." $2}' "$name.lean" | LC_ALL=C sort)" = "$(cut -d"'" -f2 "$name.log" | LC_ALL=C sort)"
    echo "$name verified $(grep -c '^theorem ' "$name.lean") theorems"
  done
  test "$(grep -c '^theorem ' ScoreCorrection.lean)" = 9
  test "$(grep -c '^theorem ' Donor.lean)" = 8
  test "$(grep -h '^theorem ' GibbsRow.lean Distinct.lean Shuffle.lean | grep -c '^theorem ')" = 34
)
