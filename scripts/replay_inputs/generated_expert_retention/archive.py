#!/usr/bin/env python3
"""Verify and unpack the generated expert-retention receipts."""

import argparse
import gzip
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2] / "results/general_benchmarks_evidence_loss"
PREFIX = "ld-generated-expert-retention-"
PINS = {
    "manifest.json": "e4849ee80dafaa14c6d33289553b42873c8aef80e74cdde48de6792a48e1a0ed",
    "summary.json.gz": "b91e6f527bb5e8aa243e92ea21eda6ca8b7f54f1752be433cad0e5506e6aea1e",
    "replay-summary.json.gz": "e27f07d75764f102d1b39828289958d368835567e07451fdff32a6b4a12c4e7d",
    "replay-verification.json": "8d6686e9c78f213b69429fb5a6277672af5b88089004de18c013fb071767e739",
    "lean-audit.txt": "59edc444350f5bebc1d7be465ace9e995e8d343835e3df901c964bbf178add76",
    "execution.txt": "c56b03489a647677162edb043c83dfd4e323fcb24e44334c06da97afc8c8a60b",
}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def verify(root):
    root.mkdir(exist_ok=False, parents=True)
    receipts = {}
    for name, expected in PINS.items():
        data = (RESULTS / f"{PREFIX}{name}").read_bytes()
        assert sha256(data).hexdigest() == expected
        receipts[name] = data
    original, replay = root / "original", root / "replay"
    for dest, source in ((original, "summary.json.gz"), (replay, "replay-summary.json.gz")):
        write(dest / "manifest.json", receipts["manifest.json"])
        write(dest / "summary.json", gzip.decompress(receipts[source]))
    actual = subprocess.check_output([sys.executable, "-B", str(HERE / "verify.py"), "--original", str(original), "--replay", str(replay)])
    assert actual == receipts["replay-verification.json"]
    audit = receipts["lean-audit.txt"].decode()
    assert sha256((HERE / "ExpertReadLocality.lean").read_bytes()).hexdigest() in audit
    assert audit.count("depends on axioms") == 5 and "sorryAx" not in audit
    for name in ("replay-verification.json", "lean-audit.txt", "execution.txt"):
        write(root / name, receipts[name])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", type=Path, help="fresh output directory for exact archived receipts")
    args = parser.parse_args()
    if not __debug__:
        parser.error("verification requires active assertions")
    if args.prepare:
        verify(args.prepare)
    else:
        with TemporaryDirectory(prefix="kam-expert-retention-audit-") as temp:
            verify(Path(temp) / "archive")
    print("Verified the generated retention outcomes, paired independent replay and five-theorem audit.")
