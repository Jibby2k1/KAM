#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
shasum -a 256 -c PACKAGE.sha256
(
    cd source
    shasum -a 256 -c E232_STAGE.sha256
    shasum -a 256 -c PRE_GENERATED_E232.sha256
)
scratch=$(mktemp -d "${TMPDIR:-/tmp}/e232-public-check-XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
python3 -B source/verify_e232.py --admission receipts/admission.json --summary "$scratch/summary.json"
cmp receipts/summary.json "$scratch/summary.json"
python3 -B - <<'PY'
from hashlib import sha256
import json
from pathlib import Path
def file(name):
    return Path(name).read_bytes()
def digest(name):
    return sha256(file(name)).hexdigest()
assert digest("receipts/admission.json") == "36b33476fa37f576053cd704254da92418c071e63f5eec235625e556925ef4bb"
assert digest("receipts/summary.json") == "af8d4ea173b45eceaa9ddbdf272200f84f2e943e2edc28814e846d734bd38882"
assert digest("source/E232_STAGE.sha256") == "5b60728ed57685cd4b019c7281e2831ec45828b9aec30c87eb780efdc7dff58d"
assert digest("receipts/v1-source-manifest.sha256") == "067c86b99b66828ed9d9f4bb5f7e5b046f5979dc6ac3a13994d0f8a0f757d22e"
assert file("receipts/process-status.txt") == b"runner_exit=0\nverifier_exit=0\n"
a = json.loads(file("receipts/admission.json"))
width = a["by_width"]
assert sum(w["parity_counts"]["live_full_norm_raw"] for w in width.values()) == 40
assert sum(w["parity_counts"]["e225_recomputed_raw"] for w in width.values()) == 64
s = json.loads(file("receipts/summary.json"))
assert sum(v for w in s["by_width_gate"].values() for c in w.values() for v in c.values()) == 16
print("E232 generated qualification, four widths and sixteen precision cells, verified.")
PY
