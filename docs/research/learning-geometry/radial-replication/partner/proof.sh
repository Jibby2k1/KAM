#!/bin/sh
set -eu
cd "$(dirname "$0")"
lean --version
cache=$(mktemp -d "$PWD/.lean.XXXXXX")
trap 'rm -f "$cache"/Anchor.olean* "$cache"/Anchor.ir; rmdir "$cache"' EXIT
base=../training-reference/anchor/proof
shasum -a 256 "$base/Anchor.lean" Link.lean
lean -DwarningAsError=true -R "$base" -o "$cache/Anchor.olean" "$base/Anchor.lean"
export LEAN_PATH="$cache:${LEAN_PATH:-}"
lean -DwarningAsError=true Link.lean
