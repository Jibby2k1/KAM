#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
bin="${LEAN_BIN:-lean}"
"$bin" --version | grep -F 'version 4.23.0,'
work=$(mktemp -d "$PWD/.audit.XXXXXX")
trap 'rm -f "$work"/*.lean "$work"/*.olean "$work"/*.log; rmdir "$work"' EXIT
export LEAN_PATH="$work:${LEAN_PATH:-}"
cp "${PC80:-../pc-80-proof}"/{Bernoulli,Curvature,Table,Steps}.lean "$work/"
cp SetMass.lean Witness.lean Controls.lean "$work/"
cd "$work"
shasum -a 256 -sc ../BASE.sha
total=0
for name in Bernoulli Curvature Table Steps SetMass Witness Controls; do
  if grep -E '(^|[^[:alnum:]_])(sorry|admit|axiom|sorryAx|native_decide|set_option)([^[:alnum:]_]|$)' "$name.lean"; then exit 1; fi
  "$bin" -DwarningAsError=true -o "$name.olean" "$name.lean" | tee "$name.log"
  case "$name" in
    Bernoulli|Curvature|Table|Steps) ns=Gain ;;
    *) ns=SetMass ;;
  esac
  if grep -vE "^'${ns}\\.[a-z_]+' (depends on axioms: \\[propext(, Classical\\.choice)?(, Quot\\.sound)?\\]|does not depend on any axioms)$" "$name.log"; then exit 1; fi
  test "$(awk -v ns="$ns" '/^theorem / {print ns "." $2}' "$name.lean" | LC_ALL=C sort)" = "$(cut -d"'" -f2 "$name.log" | LC_ALL=C sort)"
  n=$(grep -c '^theorem ' "$name.lean")
  if test "$ns" = SetMass; then total=$((total + n));fi
  echo "$name verified $n theorems"
done
test "$total" = 37
echo "Verified $total new statements"
