#!/bin/bash
set -euo pipefail
umask 077

[[ $# == 1 && -d "$1" && ! -L "$1" && -O "$1" ]]
output=$(cd -- "$1" && pwd -P)
[[ -z $(ls -A "$output") ]]
leaf=$(cd -- "$(dirname -- "$0")" && pwd -P)
original=$leaf/..
files=()
while read -r expected name; do
  [[ "$expected" =~ ^[a-f0-9]{64}$ && "$name" =~ ^[A-Za-z0-9_.-]+$ && -f "$original/$name" ]]
  files+=("$name")
done < "$original/SOURCE.sha256"
[[ "${#files[@]}" == 11 ]]
(cd "$original" && shasum -a 256 -c SOURCE.sha256)
for path in "${files[@]}"; do
  cp "$original/$path" "$output/"
done
for path in REPLAY_AMENDMENT.md replay_wire.py fixture_replay_wire.py replay.patch; do
  cp "$leaf/$path" "$output/"
done
cd "$output"
patch --batch --forward -p0 < replay.patch
bash -n recipient_age.sbatch
shasum -a 256 "${files[@]}" REPLAY_AMENDMENT.md replay_wire.py fixture_replay_wire.py replay.patch > SOURCE.sha256
shasum -a 256 SOURCE.sha256
