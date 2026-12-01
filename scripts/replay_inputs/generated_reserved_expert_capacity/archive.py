#!/usr/bin/env python3
"""Verify or restore the fixed-capacity retention receipts."""

import argparse
import gzip
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2] / "results/general_benchmarks_evidence_loss"
PREFIX = "ld-generated-reserved-expert-capacity-"
PINS = {
    "manifest.json": "ccb747f5d366110b2b9bf2a123dc5ec7e5605e259624ccb1f3f81b104130442f",
    "summary.json.gz": "73b9318d5b2c0ec61ec6eccbb91f3a468a98c83df46844c2921ab5ae08960535",
    "replay-summary.json.gz": "ee52e6830ac76385bcd9854fc8f3cae2c5b3b30b4f123e36011227257fba17ff",
    "replay-verification.json": "acaac7ff01237a0a248b0f3724d75f0cf12d199edd689988402366f84094dd5b",
    "execution.txt": "a8e87ce6be5519a2633069617aed6571fb9deac47a6f53527c8c439b5a2c49c0",
}


def verify(root):
    root.mkdir(exist_ok=False, parents=True)
    receipts = {}
    for name, expected in PINS.items():
        data = (RESULTS / f"{PREFIX}{name}").read_bytes()
        assert sha256(data).hexdigest() == expected
        receipts[name] = data
    original, replay = root / "original", root / "replay"
    for path, key in ((original,"summary.json.gz"),(replay,"replay-summary.json.gz")):
        path.mkdir()
        (path / "manifest.json").write_bytes(receipts["manifest.json"])
        (path / "summary.json").write_bytes(gzip.decompress(receipts[key]))
    check = subprocess.check_output([sys.executable,"-B",str(HERE / "verify.py"),"--original",str(original),"--replay",str(replay)])
    assert check == receipts["replay-verification.json"]
    for name in ("replay-verification.json","execution.txt"):
        (root / name).write_bytes(receipts[name])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare",type=Path,help="fresh destination for archive receipts")
    args = parser.parse_args()
    if not __debug__:
        parser.error("verification requires active assertions")
    if args.prepare:
        verify(args.prepare)
    else:
        with TemporaryDirectory(prefix="kam-verify-reserved-experts-") as tmp:
            verify(Path(tmp) / "archive")
    print("Verified paired fixed-capacity retention, selector gates, occupancy and exact replay.")
