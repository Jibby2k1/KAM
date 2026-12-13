#!/bin/sh
set -eu
cd "$(dirname "$0")"
width=../../width-transfer/proof
build=$(mktemp -d "$PWD/.token.XXXXXX")
cleanup() {
  for name in Stability Tight Envelope; do
    rm -f "$build/$name.olean"
  done
  rmdir "$build"
}
trap cleanup EXIT
export LEAN_PATH="$build:${LEAN_PATH:-}"
lean --version
for name in Stability Tight Envelope; do
  (cd "$width" && lean -DwarningAsError=true --root=. -o "$build/$name.olean" "$name.lean") > /dev/null
done
lean -DwarningAsError=true Token.lean
