#!/bin/sh
set -eu
mathlib=${1:?pinned Mathlib checkout required}
lean=${2:?Lean interpreter required}
lake=${3:?Lake executable required}
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
mathlib=$(CDPATH= cd -- "$mathlib" && pwd)
lean=$(CDPATH= cd -- "$(dirname "$lean")" && pwd)/$(basename "$lean")
lake=$(CDPATH= cd -- "$(dirname "$lake")" && pwd)/$(basename "$lake")
repo=$(CDPATH= cd -- "$here/../../.." && pwd)
cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c SHA256SUMS
else
    shasum -a 256 -c SHA256SUMS
fi
"$lean" --version | grep -F 'Lean (version 4.23.0,' | grep -F 'commit 50aaf682e9b74ab92880292a25c68baa1cc81c87, Release)' >/dev/null
test "$(git -C "$mathlib" rev-parse HEAD)" = "37df177aaa770670452312393d4e84aaad56e7b6"
test "$(cat "$mathlib/lean-toolchain")" = "leanprover/lean4:v4.23.0"
libraries=$(cd "$mathlib" && PATH="$(dirname "$lake"):$PATH" "$lake" env printenv LEAN_PATH)
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
cp RotarySiLUOrder.lean AuditRotarySiLUOrder.lean \
    "$repo/docs/research/LearningDynamics.lean" "$repo/docs/research/SiLUBinding.lean" "$scratch/"
cd "$scratch"
export LEAN_PATH="$scratch:$libraries"
for module in LearningDynamics SiLUBinding RotarySiLUOrder; do
    "$lean" -DwarningAsError=true -o "$module.olean" "$module.lean"
done
"$lean" -DwarningAsError=true AuditRotarySiLUOrder.lean > actual-audit.txt
sed -n '5,$p' "$here/lean-audit.txt" > expected-audit.txt
cmp actual-audit.txt expected-audit.txt
printf '%s\n' 'Recompiled rotary/SiLU proof with warnings as errors and matched all 14 axiom entries.'
