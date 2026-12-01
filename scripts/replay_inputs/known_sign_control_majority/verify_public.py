"""Offline verification of the generated-only sign-control archive."""

import json
from hashlib import sha256
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def verify():
    manifest = load(HERE / "manifest.json")
    for relative, expected in manifest["files"].items():
        assert digest(REPO / relative) == expected
    plan, lock, seal = (load(HERE / name) for name in ("protocol.json", "lock.json", "calibration.json"))
    assert lock["protocol_sha256"] == digest(HERE / "protocol.json")
    assert lock["runner_sha256"] == digest(HERE / "run.py")
    for role in ("repeated", "angular"):
        assert digest(REPO / plan["target_source"][role + "_source_path"]) == plan["target_source"][role + "_source_sha256"]
    result = load(REPO / manifest["result_path"])
    assert result["plan_sha256"] == lock["protocol_sha256"]
    assert result["lock_sha256"] == digest(HERE / "lock.json")
    assert result["calibration_seal_sha256"] == digest(HERE / "calibration.json")
    assert [entry["seed"] for entry in seal] == plan["seeds"]
    assert all(row["rank"] == 184 and row["nominal_calibration_families"] == 192 for row in seal)
    replay = load(HERE / "independent-replay.json")
    assert replay["aggregate_sha256"] == digest(REPO / manifest["result_path"])
    assert replay["calibration_sha256"] == result["calibration_seal_sha256"]
    assert replay["byte_identical_second_process"] is True
    keys = ("seed", "mode", "method", "subset")
    modes = [entry["name"] for entry in plan["modes"]]
    subset_names = ("all", "affected", "unaffected")
    records = {(r["seed"], r["mode"], r["method"], r["subset"]): r for r in result["records"]}
    assert len(records) == len(result["records"]) == len(plan["seeds"]) * len(modes) * len(plan["methods"]) * 3
    for mode in modes:
        for method in plan["methods"]:
            aggregate = result["counts"][mode][method]
            for subset in subset_names:
                rows = [records[seed, mode, method, subset] for seed in plan["seeds"]]
                for col, value in aggregate[subset].items():
                    assert all(type(row[col]) is int and row[col] >= 0 for row in rows)
                    assert value == sum(row[col] for row in rows)
                row = aggregate[subset]
                assert row["views"] == row["families"] * plan["views_per_family"]
                assert row["orient_decoded_correct"] + row["orient_decoded_wrong"] + row["orient_abstained"] == row["families"]
                assert 0 <= row["wrong_accepted"] <= row["accepted"] <= row["eligible_target_views"] <= row["views"]
                assert 0 <= row["jointly_valid_control_target_wrong_accepted"] <= row["jointly_valid_control_target_accepted"] <= row["accepted"]
                for counted in rows:
                    assert set(counted) == set(keys) | set(row)
            for key, value in aggregate["all"].items():
                assert value == aggregate["affected"][key] + aggregate["unaffected"][key]
    assert result["all_registered_result_gates"] and all(result["gates"].values())
    assert all(d["wrong_certified_control_votes_with_truthful_bounds"] == 0 for d in result["diagnostics"])
    print("Verified archived generated sources, exact replay commitments and count aggregates.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Verification requires active assertions.")
    verify()
