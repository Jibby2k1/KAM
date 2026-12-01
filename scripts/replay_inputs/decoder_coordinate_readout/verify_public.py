"""Verify E166 commitments, frozen geometry and the no-rescue decision."""
from hashlib import sha256
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
ORIGINAL = {
    "receipts/design-lock.json": "85d09b28c1c07e29cb971a68b5a9f30d875abdaaf746a1b1cea879ea24a2cfd7",
    "receipts/held.json": "36db3f9adb34d8cfa2e0bc77f7f5dd9a1e6f0a075ef61677926a4a146f99b7ff",
    "receipts/independent-readback.json": "df4f0f98bd03c48f1d1dc8d0b606c0ced30b488fb0c9a403a68282ba41022bd5",
}
SOURCE = {"README.md", "PROTOCOL.md", "design.json", "coordinates.py", "run_e166.py",
          "replay.py", "verify_public.py", "receipts/development-summary.json", *ORIGINAL}


def sha(path):
    return sha256((ROOT / path).read_bytes()).hexdigest()


def load(name):
    return json.loads((ROOT / f"receipts/{name}.json").read_bytes())


def main():
    paths = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file() or p.is_symlink()}
    assert paths == SOURCE | {"SHA256SUMS"}
    assert all(not (ROOT / p).is_symlink() for p in paths)
    read = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, delimiter, path = line.partition("  ")
        assert delimiter and path in SOURCE and path not in read and sha(path) == expected
        read[path] = expected
    assert SOURCE == read.keys()
    assert all(sha(p) == h for p, h in ORIGINAL.items())
    lock, dev, held, replay = (load(n) for n in ("design-lock", "development-summary", "held", "independent-readback"))
    assert lock["sealed_before_dev_or_held_generation"] and lock["held_dense_gap_rule_registered"]
    assert all(sha(p) == h for p, h in lock["code_sha256"].items())
    assert "dev_ids_private" not in dev and dev["private_generated_episode_count"] == 64 and not dev["held_generated"]
    assert dev["commitments"]["code"] == lock["code_sha256"]
    assert dev["original_private_development_sha256"] == replay["original_dev_sha256"] == held["development_receipt_sha256"]
    assert replay["original_held_sha256"] == sha("receipts/held.json")
    assert replay["development_and_held_non_clock_fields_reproduced_exactly"] and replay["separate_dev_and_held_process_replay"]
    assert replay["e163_still_unchanged"] and held["original_e163_preserved"]
    assert held["cohort"]["episodes"] == 128 and held["cohort"]["retained"] == held["cohort"]["scheduled_switches"] == 64
    assert all(s["rank"] == 32 and s["analytic_probability_max_abs"] <= 1e-10
               and s["head_roundtrip_max_abs"] <= 1e-10
               and s["native_probability_max_abs"] <= 1e-6
               and s["native_expected_nll_max_abs"] <= 1e-5
               for s in held["held_feature_and_covariance_fidelity"].values())
    assert held["gate"] == replay["held_gate_reproduced"]
    assert all(held["gate"]["replicated_dense_gap_gate"].values()) and not held["gate"]["passed"]
    assert abs(held["gate"]["closure_fraction"] + 0.49628701636982553) <= 1e-12
    print("E166 package verified. The dense gap replicated and the coordinate rescue missed.")


if __name__ == "__main__":
    main()
