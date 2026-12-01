"""Verify the exact E172 protocol, outcome commitment, and count rollup."""
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def hashes(path):
    return dict(line.split()[::-1] for line in path.read_text().splitlines())


def main():
    manifest = hashes(ROOT / "SHA256SUMS")
    files = {f.name for f in ROOT.iterdir() if f.is_file()}
    assert set(manifest) == files - {"SHA256SUMS"}
    assert all(digest(ROOT / name) == expect for name, expect in manifest.items())
    raw = json.loads((ROOT / "aggregate-v1.json").read_bytes())
    pinned = hashes(ROOT / "prescore-sha256.txt")
    assert all(digest(ROOT / name) == expect for name, expect in pinned.items())
    assert raw["protocol_sha256"] == pinned["PROTOCOL.md"] and raw["publisher_release_clock"]
    assert raw["total_rows"] == 216
    flat = [row for year in raw["native_panels"].values() for row in year.values()]
    assert len(flat) == 8 and sum(row["rows"] for row in flat) == 216
    assert raw["generated_fixture"]["generated_history_cutoffs"] == 37324
    assert raw["pooled_earliest_delayed_promotion_waits"] == {"1": 1, "2": 1}
    assert not sum(r["delayed_necessary_rows"] for r in raw["native_panels"]["2024"].values())
    assert sum(r["delayed_necessary_rows"] for r in raw["native_panels"]["2026"].values()) == 2
    expected = {"arrival_oracle": (3, 117), "quarantine_0": (3, 117), "quarantine_1": (2, 169),
                "quarantine_2": (0, 186), "exact_cold_copy_reference": (0, 119)}
    assert set(raw["pooled_policies"]) == set(expected)
    for name, (n, count) in expected.items():
        assert sum(row["policy_results"][name]["retained_at_final"] for row in flat) == count
        for mode in ("as_issued", "retrospective_from_final"):
            summary = raw["pooled_policies"][name][mode]
            assert summary == {"queries": 1568, "mismatch": n, "false_absence": 0, "false_presence": 0}
            for key, val in summary.items():
                assert sum(row["policy_results"][name][mode][key] for row in flat) == val
    print("Verified the E172 source commitments and all archived-discard count endpoints.")


if __name__ == "__main__":
    main()
