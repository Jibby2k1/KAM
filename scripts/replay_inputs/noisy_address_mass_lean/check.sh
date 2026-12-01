#!/bin/sh
set -eu
mathlib=${1:?pinned Mathlib checkout required}
lean=${2:?Lean interpreter required}
lake=${3:?Lake executable required}
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
path=$(cd "$mathlib" && "$lake" env printenv LEAN_PATH)
scratch=$(mktemp -d)
trap 'rm -r "$scratch"' EXIT HUP INT TERM
cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c SHA256SUMS
else
    shasum -a 256 -c SHA256SUMS
fi
LEAN_PATH="$scratch:$path" "$lean" -DwarningAsError=true -o "$scratch/NoisyAddressMass.olean" NoisyAddressMass.lean
LEAN_PATH="$scratch:$path" "$lean" -DwarningAsError=true AuditNoisyAddressMass.lean > "$scratch/audit"
cmp "$scratch/audit" lean-audit.txt
printf '%s\n' 'Recompiled noisy answer mass and symmetric softmax and matched all ten axiom entries.'
