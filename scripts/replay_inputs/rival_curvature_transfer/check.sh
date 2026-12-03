#!/bin/sh
set -eu

python=python3.11
if [ "$#" -ge 1 ]; then python=$1; fi
cd "$(dirname "$0")"
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c E677_STAGE.sha256
  stage=$(sha256sum E677_STAGE.sha256 | cut -d' ' -f1)
else
  shasum -a 256 -c E677_STAGE.sha256
  stage=$(shasum -a 256 E677_STAGE.sha256 | cut -d' ' -f1)
fi
scratch=$(mktemp -d /tmp/e677-replay.XXXXXX)
printf 'Replay directory %s\n' "$scratch"
"$python" -B fixture_e677.py > "$scratch/fixture.safe.json"
fit=$("$python" -B fit_e677.py --stage-sha256 "$stage" --output "$scratch/fit")
"$python" -B held_e677.py --stage-sha256 "$stage" --fitted "$scratch/fit" --fit-sha256 "$fit" \
  --output "$scratch/held"
cmp generated-fixture.safe.json "$scratch/fixture.safe.json"
cmp fit-v1/fit.safe.json "$scratch/fit/fit.safe.json"
cmp fit-v1/choices.generated.json "$scratch/fit/choices.generated.json"
cmp held-v1/held.safe.json "$scratch/held/held.safe.json"
printf '%s\n' 'Reproduced exact certificates, sealed choices and held aggregates.'
