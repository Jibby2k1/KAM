"""Verify exact artifact and measured rollup fingerprints for E174."""
from hashlib import sha256
import json
from pathlib import Path

from summarize import summarize


ROOT = Path(__file__).resolve().parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def hashes(path):
    return dict(line.split()[::-1] for line in path.read_text().splitlines())


def main():
    manifest = hashes(ROOT / "SHA256SUMS")
    files = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file()}
    assert set(manifest) == files - {"SHA256SUMS"}
    assert all(digest(ROOT / tag) == pin for tag, pin in manifest.items())
    assert all(digest(ROOT / tag) == pin for tag, pin in hashes(ROOT / "pre-timing-sha256.txt").items())
    receipts = ROOT / "receipts"
    assert all(digest(receipts / tag) == pin for tag, pin in hashes(receipts / "results-sha256.txt").items())
    score = json.loads((ROOT / "aggregate-v1.json").read_bytes())
    names = {"arm64": "timing-arm64.csv", "epyc": "timing-x86.csv"}
    for device, filename in names.items():
        assert score["source_csv_sha256"][device] == digest(receipts / filename)
        result = summarize(receipts / filename)
        assert result == score["metrics"][device]
        passes = all(result[f"65536:{width}"]["reduction_of_medians_vs_scan"]["fenwick"] >= 0.25
                     for width in (1024, 4096))
        assert passes and score["high_release_gate"][device]
        assert result["4096:32"]["reduction_of_medians_vs_scan"]["fenwick"] < 0
    assert (receipts / "fixture.txt").read_text().strip() == "Exact small-horizon histories verified: 1555"
    accounting = (receipts / "accounting.txt").read_text()
    assert accounting.startswith("53735976|COMPLETED|00:00:23|uf-dsi|0:0|")
    assert "cpu=1" in accounting and "gres/gpu" not in accounting
    print("Verified E174 independent CPU artifacts, balance and exact timed medians.")


if __name__ == "__main__":
    main()
