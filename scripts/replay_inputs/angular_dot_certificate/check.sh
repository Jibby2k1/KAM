#!/bin/sh
# Rebuild the angular certificate and compare all nine axiom rows.
set -eu
if [ "$#" -ne 3 ]; then
  printf 'usage: %s MATHLIB_DIR LEAN_BIN LAKE_BIN\n' "$0" >&2
  exit 2
fi
mathlib=$(CDPATH='' cd -- "$1" && pwd)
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
cp "$package/AngularDotCertificate.lean" "$package/AuditAngularDotCertificate.lean" "$work/"
cd "$mathlib"
angle_module=Geometry/Euclidean/Angle/Unoriented/Basic
checksum=$(shasum -a 256 "Mathlib/$angle_module.lean")
[ "${checksum%% *}" = 0fdfe6cc1a4ca760f44efdeef9de26ca7dc7f25ab65253416ab6dd1fe67db3d0 ]
cached="$mathlib/.lake/build/lib/lean/Mathlib"
search_path=$work
if [ ! -f "$cached/$angle_module.olean" ]; then
  overlay="$work/overlay"
  mkdir -p "$overlay/Mathlib/$(dirname "$angle_module")"
  for entry in "$cached/"*; do
    name=$(basename "$entry")
    if [ "$name" != Geometry ]; then
      ln -s "$entry" "$overlay/Mathlib/$name"
    fi
  done
  "$lake" env "$lean" -DwarningAsError=true --root="$mathlib" \
    -o "$overlay/Mathlib/$angle_module.olean" "Mathlib/$angle_module.lean"
  search_path="$overlay:$work"
fi
run_lean() {
  "$lake" env sh -c 'export LEAN_PATH="$1:$LEAN_PATH"; shift; exec "$@"' \
    sh "$search_path" "$lean" -DwarningAsError=true --root="$work" "$@"
}
run_lean -o "$work/AngularDotCertificate.olean" "$work/AngularDotCertificate.lean"
run_lean "$work/AuditAngularDotCertificate.lean" > "$work/lean-audit.txt"
cmp "$package/lean-audit.txt" "$work/lean-audit.txt"
printf 'Recompiled Lean source and matched the nine-theorem axiom audit.\n'
