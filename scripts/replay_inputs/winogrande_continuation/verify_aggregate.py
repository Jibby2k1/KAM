"""Independently check the safe WinoGrande release and endpoint arithmetic."""

from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
CAL = "4db59af2e0825120e30155fe39c9766a6d5ebd00d52ff4ef10bd2ee2c8a6c3da"
HELD = "ba94a76f73deb995111886e5199fff0eca14f4849ba4b66f69e7610123588331"
SOURCE = "a875a0cab71dc4a8bf8c41c623ebf28bc1d280cc92f89d3477c84d4a049296fb"
BASE = "0-untouched-pretrained"
SCOPES = ("strict_correct", "canonical_first_tie_correct", "binary_nll", "gold_suffix_nll")


def sealed(name, pin):
    raw = (ROOT / "receipts" / name).read_bytes()
    assert sha256(raw).hexdigest() == pin
    return json.loads(raw)


def main():
    assert __debug__
    calibration = sealed("calibration-aggregate.json", CAL)
    assert calibration["rows"] == 192 and calibration["role"] == "calibration"
    assert calibration["competence"]["untouched_strict_correct"] == 147
    assert calibration["competence"]["invariant_choice_correct"] == 99
    assert calibration["competence"]["passed"] and not calibration["held_token_or_source_rows_read"]
    final = sealed("held-aggregate.json", HELD)
    source = sealed("held-role-source.json", SOURCE)
    assert final["source_role_receipt_sha256"] == SOURCE
    assert final["calibration_decision_sha256"] == source["calibration_decision_sha256"] == CAL
    assert final["frozen_protocol_pins"] == calibration["frozen_protocol_pins"] == source["frozen_protocol_pins"]
    n = final["rows"]
    assert n == source["rows"] == source["suffix_token_lists_equal_between_candidates"] == 1267
    assert source["exact_prefix_splits"] == source["requests"] == 2 * n and not source["gold_role_opened"]
    assert final["aggregate_only"] and final["labels_read_after_all_score_seals"]
    assert final["publisher_inline_and_sidecar_labels_equal"] and not final["native_leaderboard_labels_read"]

    metrics = final["matched_held"]
    reports = final["by_checkpoint"]
    seeds = metrics["bootstrap"]["fixed_seed_order"]
    assert seeds == [731201, 731211, 731221] and metrics["bootstrap"]["components"] == 821
    assert metrics["bootstrap"]["draws"] == 4096
    groups = {arm: [f"{s}-lower_lr_kl05-{arm}" for s in seeds] for arm in ("kam", "dot")}
    groups["untouched"] = [BASE]
    assert set(reports) == {key for keys in groups.values() for key in keys}
    for report in reports.values():
        assert report["rows"] == n and report["gold_suffix_tokens"] == 7102
        assert report["tied"]["count"] == 0 and report["strict_correct"] == report["canonical_first_tie_correct"]
        score = report["strict_correct"]
        assert score["rate"] == score["count"] / n

    def value(row, field):
        return row[field]["rate"] if isinstance(row[field], dict) else row[field]

    for field in SCOPES:
        raw_points = [
            value(reports[a], field) - value(reports[b], field)
            for a, b in zip(groups["kam"], groups["dot"], strict=True)
        ]
        item = metrics[field]
        assert isclose(mean(raw_points), item["point"], rel_tol=0, abs_tol=1e-13)
        assert all(isclose(a, b, rel_tol=0, abs_tol=1e-13)
                   for a, b in zip(raw_points, item["per_fixed_seed"], strict=True))
    counts = {arm: sum(reports[k]["strict_correct"]["count"] for k in keys) for arm, keys in groups.items()}
    assert counts == {"untouched": 914, "kam": 2749, "dot": 2743}
    assert final["fair_chance_controls"]["invariant_choice_correct"] == 628
    print(json.dumps({"correct": counts, "rows_per_checkpoint": n, "exact_token_encodings": 2 * n,
                      "matched_accuracy_percentage_points": 100 * metrics["strict_correct"]["point"],
                      "complete_official_validation": True}, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
