#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
shasum -a 256 -c PACKAGE.sha256
(
 cd source
 shasum -a 256 -c E247_STAGE.sha256
 shasum -a 256 -c PRE_METADATA_E247.sha256
 "${PYTHON311:-python3.11}" -B fixture_e247.py | diff - generated-fixture.json
)
(
 cd transport
 shasum -a 256 -c TRANSPORT_LAYER.sha256
)
"${PYTHON311:-python3.11}" -B verify_e247.py
