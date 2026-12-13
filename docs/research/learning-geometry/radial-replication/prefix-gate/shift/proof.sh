#!/bin/sh
set -eu
cd "$(dirname "$0")"
lean --version
cache=$(mktemp -d "$PWD/.lean.XXXXXX")
trap 'rm -f "$cache/Blend.olean" "$cache/Blend.olean.private" "$cache/Blend.olean.server" "$cache/Blend.ir"; rm -f "$cache/Gate.olean" "$cache/Gate.olean.private" "$cache/Gate.olean.server" "$cache/Gate.ir"; rmdir "$cache"' EXIT
base=../../blend-bound/proof
shasum -a 256 "$base/Blend.lean" ../proof/Gate.lean Shift.lean
lean -DwarningAsError=true -R "$base" -o "$cache/Blend.olean" "$base/Blend.lean"
export LEAN_PATH="$cache:${LEAN_PATH:-}"
base=../proof
lean -DwarningAsError=true -R "$base" -o "$cache/Gate.olean" "$base/Gate.lean"
lean -DwarningAsError=true Shift.lean
