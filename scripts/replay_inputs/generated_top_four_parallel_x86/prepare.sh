#!/usr/bin/env bash
set -euo pipefail
stage=${1:?stage}
output=${2:?fresh output}
locksha=${3:?manifest SHA}
cd "$stage"
printf '%s  manifest.json\n' "$locksha" | sha256sum --quiet -c -
/blue/uf-dsi/rvalle1/venvs/kam/bin/python -B - <<'PY'
from hashlib import sha256
from pathlib import Path
import json
lock=json.loads(Path('manifest.json').read_bytes())
assert sha256(Path('launch-sources.sha256').read_bytes()).hexdigest()==lock['launch_sources_sha256']
PY
sha256sum --quiet -c launch-sources.sha256
(
  cd "$stage/reference"
  sha256sum --quiet -c sources.sha256
)
mkdir "$output"
mkdir "$output/candidate"
cp "$stage/candidate/build.sh" "$stage/candidate/parallel_selector.cpp" "$output/candidate/"
KAM_TOP_FOUR_REFERENCE="$stage/reference" bash "$output/candidate/build.sh"
