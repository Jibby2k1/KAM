#!/bin/sh
set -eu
lean=$1
mathlib=$2
cd "$(dirname "$0")"
search="$mathlib/.lake/build/lib/lean"
for package in "$mathlib"/.lake/packages/*/.lake/build/lib/lean; do search="$search:$package"; done
"$lean" --version
LEAN_PATH="$search" "$lean" -DwarningAsError=true NearestAttainableDose.lean
