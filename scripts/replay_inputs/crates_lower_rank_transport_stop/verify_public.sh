#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
shasum -a 256 -c PACKAGE.sha256
(
 cd source
 shasum -a 256 -c E250_STAGE.sha256
 shasum -a 256 -c PRE_METADATA_E250.sha256
 "${PYTHON311:-python3.11}" -B fixture_e250.py | diff - generated-oracle.json
 "${PYTHON311:-python3.11}" -B fixture_transport_e250.py | diff - generated-transport.json
)
"${PYTHON311:-python3.11}" -B verify_e250.py
