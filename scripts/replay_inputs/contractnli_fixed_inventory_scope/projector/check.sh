#!/bin/sh
set -eu
cd "$(dirname "$0")"
shasum -a 256 -c SHA256SUMS
out="$(mktemp)"
trap 'rm -f "$out"' EXIT HUP INT TERM
"${PYTHON:-python3.11}" -B fixture.py > "$out"
cmp exact-fixture.safe.json "$out"
printf '%s\n' 'Generated replay exactly verified.'
