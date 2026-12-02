"""Verify E241 aggregate receipts and the primary normalization decision."""

from hashlib import sha256
import json
from math import isclose
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RECEIPTS = {
    "aggregate": "04600e0ad5e240dba4f372064da320fa6784c3d9ee8bdcf7d83b719e0a184a84",
    "terminal": "cdebea2a45d6189a24478b87f04b55bf8a206111e179c15eb803204a023f4ac5",
}


def read(name):
    raw = (ROOT / "receipts" / f"{name}.json").read_bytes()
    assert sha256(raw).hexdigest() == RECEIPTS[name]
    return json.loads(raw)


def near(a, b):
    return isclose(a, b, rel_tol=0, abs_tol=1e-12)


def main():
    assert __debug__
    agg, terminal = read("aggregate"), read("terminal")
    assert agg["aggregate_only"] and agg["roles_opened_after_historical_and_numerical_exact_gates"]
    assert terminal["status"] == "blinded-sealed-awaiting-historical-parity"
    assert terminal["seal_sha256"] == agg["score_seal_sha256"]
    assert agg["native_words"] == 256 and agg["native_teacher_forced_steps"] == 283
    assert agg["conditional_bootstrap"] == {"count": 8192, "seed": 232731}
    hist = agg["historical_parity"]
    assert hist["passed"] and hist["original_versus_e200"]["rows"] == 2560
    replay = hist["original_versus_e225_and_late_arm_parity"]
    assert replay["no_op_rows"] == 2560 and replay["mismatch_counts"] == [0, 0, 0]
    assert replay["e225_late_projected_rows"] + replay["e225_late_rotated_rows"] == 4096
    movement = agg["pooled_blind_numerics"]
    assert movement["all_passed"] and movement["batches"] == 33 and movement["target_steps"] == 283
    for control in movement["by_blind_center"].values():
        for mode in control["normalized_head_input_movements"].values():
            assert near(abs(mode["projected"] - mode["rotated"]) / ((mode["projected"] + mode["rotated"]) / 2),
                        mode["relative_mismatch_to_mean"])
            assert mode["passed"] and mode["relative_mismatch_to_mean"] <= .10

    results = {}
    for center in ("true_center", "sham_center"):
        row = agg["all"][center]
        results[center] = {}
        for mode in ("post", "pre_recomputed", "pre_frozen_gain"):
            project, rotate = [row["absolute"][f"{mode}_{arm}"] for arm in ("projected", "rotated")]
            effect = row["contrasts"][mode]["projected_minus_rotated_joint_nll"]
            results[center][mode] = effect["point"]
            assert near(effect["point"], project["joint_word_nll"]["point"] - rotate["joint_word_nll"]["point"])
            greedy = row["contrasts"][mode]["rotated_minus_projected_greedy"]["point"]
            assert near(greedy, rotate["joint_greedy_exact"]["point"] - project["joint_greedy_exact"]["point"])
    primary = agg["primary"]
    assert near(primary["point"], results["true_center"]["post"])
    assert agg["primary_passed"] is (primary["point"] >= .10 and primary["conditional_paired_95"][0] > 0)
    print(json.dumps({"verified_primary": primary, "matched_contrasts": results, "historical_parity": True},
                     sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
