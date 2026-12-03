#!/bin/sh
set -eu
mathlib=$(cd "${1:?built Mathlib checkout required}" && pwd)
lean=${2:?absolute Lean executable required}
cd "$(dirname "$0")"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-robust-gap.XXXXXX")
trap 'rm -f "$scratch/RobustWriteGap.olean" "$scratch/audit.txt"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dependency in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
    export LEAN_PATH="$LEAN_PATH:$dependency"
done
"$lean" -DwarningAsError=true -o "$scratch/RobustWriteGap.olean" RobustWriteGap.lean
"$lean" -DwarningAsError=true AuditRobustWriteGap.lean > "$scratch/audit.txt"
cmp lean-audit.txt "$scratch/audit.txt"
printf '%s\n' "Verified seven robustness theorems against the standard-axiom audit."
