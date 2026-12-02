#!/bin/sh
set -eu
python=${1:-python3.11}
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c SHA256SUMS
else
  shasum -a 256 -c SHA256SUMS
fi
scratch=$(mktemp -d "${TMPDIR:-/tmp}/kam-contractnli-v3.XXXXXX")
trap 'rm -f "$scratch/fixture" "$scratch/bridge" "$scratch/dev-count"; rmdir "$scratch"' EXIT
"$python" -B verify_dev_parent.py --v1-safe-receipts-directory parent-v1-safe-receipts --output "$scratch/bridge"
cmp dev-transport-v1-bridge.safe.json "$scratch/bridge"
"$python" -B fixture.py > "$scratch/fixture"
cmp exact-fixture.safe.json "$scratch/fixture"
if [ "$#" -eq 3 ]; then
  "$python" -B dev_blank_audit.py --train "$2" --dev "$3" \
    --v2-bridge dev-transport-v1-bridge.safe.json --output "$scratch/dev-count"
  cmp dev-blank-diagnostic.safe.json "$scratch/dev-count"
fi
printf '%s\n' 'Verified the V3 generated fixtures and unopened-body parent-chain replay.'
