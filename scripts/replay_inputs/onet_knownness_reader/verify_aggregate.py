"""Independently check the public aggregate for the frozen O*NET comparison."""

from fractions import Fraction
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CAL_SHA = "c1571f5c6cfdc6658c5ae0ba076df385f9c8724e0d9c23410685fa054613a068"
HELD_SHA = "129e2db1dff0069abc3831542ceece26907496f352ac7d88a05e2e5a1505a2c2"
SEEDS = (731201, 731211, 731221)
BASE = "0-untouched-pretrained"


def read_sealed(name, expected):
    raw = (ROOT / "receipts" / name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == expected
    return json.loads(raw)


def main():
    assert __debug__
    calibration = read_sealed("calibration-decision.json", CAL_SHA)
    held = read_sealed("held-decision.json", HELD_SHA)
    cells = held["held_metrics_by_checkpoint"]
    keys = {(seed, arm): f"{seed}-lower_lr_kl05-{arm}" for seed in SEEDS for arm in ("kam", "dot")}
    assert set(cells) == {BASE, *keys.values()}
    assert held["calibration_release_sha256"] == CAL_SHA
    assert held["scorer_opened_after_all_seals"] is True
    assert held["thresholds"] == calibration["thresholds"]
    for cell in cells.values():
        for view in ("once", "repeated"):
            m = cell[view]
            assert m["pairs"] == 96
            assert m["known_exact_owner"] + m["wrong_known_owner_accepted"] + m["known_abstained"] == 96
            assert m["balanced_known_owner_and_absence_accuracy"] == (
                m["known_exact_owner"] + m["absent_abstain"]
            ) / 192
            assert max(m["known_exact_owner"] + m["absent_abstain"] - 96, 0) <= m["joint_exact_pair"]
            assert m["joint_exact_pair"] <= min(m["known_exact_owner"], m["absent_abstain"])

    arm_cells = {arm: [cells[keys[seed, arm]] for seed in SEEDS] for arm in ("kam", "dot")}
    arm_cells["untouched"] = [cells[BASE]]
    totals = {
        arm: {
            "pairs": len(group) * 96,
            "joint_once": sum(cell["once"]["joint_exact_pair"] for cell in group),
            "known_once": sum(cell["once"]["known_exact_owner"] for cell in group),
            "absent_once": sum(cell["once"]["absent_abstain"] for cell in group),
            "joint_repeated": sum(cell["repeated"]["joint_exact_pair"] for cell in group),
        }
        for arm, group in arm_cells.items()
    }
    assert [totals[arm]["joint_once"] for arm in ("untouched", "kam", "dot")] == [15, 44, 51]

    effects = [
        Fraction(cells[keys[seed, "kam"]]["once"]["joint_exact_pair"]
                 - cells[keys[seed, "dot"]]["once"]["joint_exact_pair"], 96)
        for seed in SEEDS
    ]
    point = sum(effects) / len(effects)
    primary = held["paired_primary"]
    paired = primary["primary_1x_joint_exact_uncertainty"]
    index = primary["column_order"].index("pooled_kam_minus_dot")
    lower, upper = paired["family95"][index]
    assert abs(paired["point"][index] - float(point)) < 1e-14
    assert paired["cases"] == 96 and paired["families"] == 11 and lower < point < upper
    positive_count = sum(effect > 0 for effect in effects)
    assert primary["paired_seed_positive_count"] == positive_count
    passed = point >= Fraction(3, 100) and lower > 0 and positive_count >= 2
    assert primary["registered_scoped_favorable_kam_effect"] is passed
    assert held["exact_authority_ceiling"]["joint_pairs"] == 96
    assert held["e219_lexical_control"]["joint_pairs"] == 0
    print(json.dumps({
        "primary_favorable_kam_effect": passed,
        "paired_positive_seeds": positive_count,
        "family95_percentage_points": [100 * lower, 100 * upper],
        "paired_percentage_points": float(100 * point),
        "held_totals": totals,
    }, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
