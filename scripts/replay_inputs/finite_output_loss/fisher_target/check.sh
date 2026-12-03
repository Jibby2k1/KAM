#!/bin/sh
set -eu
mathlib=$(cd "${1:?built Mathlib checkout required}" && pwd)
lean=${2:?absolute Lean executable required}
source_dir=$(cd "$(dirname "$0")" && pwd)
scratch=$(mktemp -d)
trap 'rm -f "$scratch/FiniteOutputLoss.lean" "$scratch/FiniteOutputLoss.olean" "$scratch/audit.txt"; rmdir "$scratch"' EXIT
export LEAN_PATH="$scratch:$mathlib/.lake/build/lib/lean"
for dependency in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do
    LEAN_PATH="$LEAN_PATH:$dependency"
done
cp "$source_dir/../FiniteOutputLoss.lean" "$scratch/FiniteOutputLoss.lean"
(cd "$scratch" && "$lean" -DwarningAsError=true -o FiniteOutputLoss.olean FiniteOutputLoss.lean)
(cd "$source_dir" && "$lean" -DwarningAsError=true FisherTarget.lean) > "$scratch/audit.txt"
cmp "$source_dir/lean-audit.txt" "$scratch/audit.txt"
