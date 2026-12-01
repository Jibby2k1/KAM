#!/usr/bin/env python3
"""Verify and optionally restore the frozen early-fallback replay bundle."""

import argparse
import gzip
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RESULTS = REPO / "results/general_benchmarks_evidence_loss"
PREFIX = "ld-generated-fisher-failfast-"
RECEIPTS = {
    "manifest.json": "75c43f6542f7b2b68c671c8327df700cd2dac9476e74a641bbee2e89718b94af",
    "summary.json.gz": "0c3c1a523370a18e1da06ac7e2e1540af7ee3003f584a5cd141b05ec845b114b",
    "verification.json": "346e3cb9c68e864e03c95011e281b3d195914bae912ea265de9560553ebd571f",
    "execution.txt": "82579c1f9f1cd6f56118883adaa049598d81bcd0c50fba18d9df49571cc31d92",
    "independent-replay.json": "dfe02973e3c0cce38bd82791de882511e1482e0d18480f959152a800470e349f",
    "model-retrospective.json": "0546fbb6d000f0807ab292337d4202d49fb879f5c796fba8b14f5febfce281c8",
}
SUMMARY_RAW_SHA256 = "6e028b83aea34279d6bc4ae49a4a96077690d962e67c823d8b8457b87ded51d0"


def archive(run):
    run.mkdir(parents=True, exist_ok=False)
    for alias, expected in RECEIPTS.items():
        raw = (RESULTS / f"{PREFIX}{alias}").read_bytes()
        assert sha256(raw).hexdigest() == expected, alias
        name = alias
        if alias == "summary.json.gz":
            raw = gzip.decompress(raw)
            assert sha256(raw).hexdigest() == SUMMARY_RAW_SHA256
            name = "summary.json"
        with (run / name).open("xb") as stream:
            stream.write(raw)

    verification = subprocess.check_output([sys.executable, "-B", str(HERE / "verify_receipt.py"), "--work", str(run)])
    assert verification == (run / "verification.json").read_bytes()
    trace = subprocess.check_output([sys.executable, "-B", str(HERE / "model_retrospective.py")])
    assert trace == (run / "model-retrospective.json").read_bytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", type=Path, help="fresh directory to restore the original receipts")
    args = parser.parse_args()
    if not __debug__ or sys.version_info < (3, 10):
        parser.error("verification requires active assertions and Python 3.10 or later")
    if args.prepare is None:
        with tempfile.TemporaryDirectory(prefix="kam-fisher-failfast-") as temp:
            archive(Path(temp) / "run")
    else:
        archive(args.prepare.resolve())
    print("Verified the frozen generated Fisher receipts and separate four-case threshold replay.")


if __name__ == "__main__":
    main()
