#!/bin/sh
set -eu
mathlib=$(cd "${1:?built Mathlib checkout required}" && pwd)
lean=${2:?absolute Lean executable required}
robust=${3:?path to RobustWriteGap.lean required}
case "$robust" in
    /*) ;;
    *) robust="$(pwd)/$robust" ;;
esac
cd "$(dirname "$0")"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-sharp-tilt.XXXXXX")
trap 'rm -f "$scratch/RobustWriteGap.lean" "$scratch/RobustWriteGap.olean" "$scratch/TiltRange.olean" "$scratch/audit.txt"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dependency in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
    export LEAN_PATH="$LEAN_PATH:$dependency"
done
cp "$robust" "$scratch/RobustWriteGap.lean"
(cd "$scratch" && "$lean" -DwarningAsError=true -o RobustWriteGap.olean RobustWriteGap.lean)
"$lean" -DwarningAsError=true -o "$scratch/TiltRange.olean" TiltRange.lean > "$scratch/audit.txt"
"$lean" -DwarningAsError=true SharpWriteEnvelope.lean >> "$scratch/audit.txt"
cmp lean-audit.txt "$scratch/audit.txt"
printf '%s\n' "Verified five sharp tilt and write theorems against the standard-axiom audit."
