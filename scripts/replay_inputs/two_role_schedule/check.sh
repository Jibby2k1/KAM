#!/bin/sh
set -eu
test "$#" -ge 1
parent=$(CDPATH= cd -- "$1" && pwd)
py=python3.11
if [ "$#" -gt 1 ]; then
  py=$2
fi
cd "$(dirname "$0")"
shasum -a 256 -c E683_STAGE.sha256
shasum -a 256 -c E683_RESULT.sha256
stage=$(shasum -a 256 E683_STAGE.sha256 | cut -d ' ' -f 1)
pin=$(shasum -a 256 fit-only.safe.json | cut -d ' ' -f 1)
scratch=$(mktemp -d)
trap 'rm -f "$scratch/fixture.json" "$scratch/fit.json" "$scratch/held.json"; rmdir "$scratch"' EXIT
"$py" -B fixture_e683.py > "$scratch/fixture.json"
cmp "$scratch/fixture.json" generated-fixture.safe.json
"$py" -B fit_e683.py --parent "$parent" --stage-sha256 "$stage" --output "$scratch/fit.json"
cmp "$scratch/fit.json" fit-only.safe.json
"$py" -B held_e683.py --fit "$scratch/fit.json" --fit-sha256 "$pin" --stage-sha256 "$stage" --output "$scratch/held.json"
cmp "$scratch/held.json" held-generated.safe.json
printf '%s\n' 'Exact fit, held and 625 generated certification cases reproduced.'
