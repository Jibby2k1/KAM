#!/bin/sh
set -eu
stage=$1
py=$2
cd "$(dirname "$0")"
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c E588_STAGE.sha256
else
  shasum -a 256 -c E588_STAGE.sha256
fi
receipt=$(mktemp)
trap 'rm -f "$receipt"' EXIT
"$py" -B fixture_e588.py --e581-stage "$stage" > "$receipt"
cmp "$receipt" generated.safe.json
printf '%s\n' 'Reproduced exact strict dose sweeps and inherited grade admission with generated arrays.'
