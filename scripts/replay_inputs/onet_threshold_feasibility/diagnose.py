"""Exploratory E220 threshold feasibility using authorized, sealed on-cluster inputs."""

from argparse import ArgumentParser
from collections import Counter
from math import inf, isfinite
from pathlib import Path

from common import checked, digest, key, plan, require, write
from grade_e220 import (
    arm_files,
    candidate_decision,
    frozen_query_mapping,
    gold_after_seals,
    source_receipt,
    validate_wire,
)
from source_e220 import verify_release


ROWS = 96
CAL_PIN = "c1571f5c6cfdc6658c5ae0ba076df385f9c8724e0d9c23410685fa054613a068"
HELD_PIN = "129e2db1dff0069abc3831542ceece26907496f352ac7d88a05e2e5a1505a2c2"


def interval(known, absent, expected):
    # The score evaluator accepts threshold -infinity to expose the raw unique top.
    winner, _, high = known
    if winner != expected:
        return "known_top_wrong_or_tied", None
    if high <= 0:
        return "known_confidence_nonpositive", None
    low = max(0.0, absent[2])
    if low >= high:
        return "absent_at_least_known_confidence", None
    return "pair_feasible", (low, high)


def direct(intervals, threshold):
    if threshold == "never":
        return 0
    return sum(left <= threshold < right for left, right in intervals)


def sweep(intervals):
    events = Counter()
    for left, right in intervals:
        require(isfinite(left) and isfinite(right) and 0 <= left < right, "invalid feasible interval")
        events[left] += 1
        events[right] -= 1
    current = best = 0
    for position in sorted(events):
        # Remove and add all events at this point before taking the maximum.
        current += events[position]
        best = max(best, current)
        require(0 <= current <= len(intervals), "invalid active interval count")
    require(current == 0 and best == max(direct(intervals, p) for p in {0, *events}), "independent maximum mismatch")
    return best


def fixture():
    codes = list(range(8))
    make = lambda first, second: [first, second, -4, -4, -4, -4, -4, -4]
    guess = lambda m, t: candidate_decision(codes, m, t)
    cases = [
        (make(4, 0), make(2, 0), 0),
        (make(2, 0), make(2, 0), 0),
        (make(2, 2), make(3, 0), 0),
        (make(-1, -2), make(1, 0), 0),
        (make(3, 0), make(5, 5), 0),
        (make(0, 5), make(0, -2), 0),
        (make(2, 0), make(1, 0), 0),
    ]
    categories, spans = zip(*(interval(guess(k, -inf), guess(a, -inf), e) for k, a, e in cases), strict=True)
    assert categories == (
        "pair_feasible", "absent_at_least_known_confidence", "known_top_wrong_or_tied",
        "known_confidence_nonpositive", "pair_feasible", "known_top_wrong_or_tied", "pair_feasible",
    )
    for theta in (0, 1, 1.5, 2, 3, 4, 5, "never"):
        assert direct([span for span in spans if span], theta) == sum(
            guess(k, theta)[0] == e and guess(a, theta)[0] is None for k, a, e in cases
        )
    assert sweep([span for span in spans if span]) == 2
    assert sweep([]) == 0 and sweep([(0.0, 2.0), (2.0, 4.0)]) == 1
    return {"generated_pairs": len(cases), "all_endpoint_and_tie_checks": True, "native_scores_opened": False}


def role(args, name, decision, decision_pin, cal, cfg):
    inputs = getattr(args, name)
    terminals, source_path, wire, gold, source_pin = inputs
    source = source_receipt(Path(source_path), source_pin, name, cfg)
    require(source_pin == decision["source_receipt_sha256"], "unexpected source role")
    require(source["calibration_release_sha256"] == (CAL_PIN if name == "held" else None), "source release mismatch")
    scores, seals = arm_files(Path(terminals), name, source, source_pin, cfg)
    require(seals == decision["sealed_checkpoint_scores"], "reference prediction seals differ")
    visible = validate_wire(Path(wire), source, cfg)
    codes, queries = frozen_query_mapping(visible, scores)
    owners, pairs = gold_after_seals(Path(gold), source, codes, queries, cfg)
    original = decision["held_metrics_by_checkpoint" if name == "held" else "calibration_primary_selected"]
    by_arm = {}
    for arm, table in scores.items():
        categories, spans = Counter(), []
        for pair_id, qids in pairs.items():
            known_id, absent_id = qids["known_once"], qids["absent_once"]
            expected = owners[known_id]["exact_expected_visible_owner"]
            require(expected is not None and owners[absent_id]["exact_expected_visible_owner"] is None, "scope changed")
            bank = codes[pair_id]
            known = candidate_decision(bank, table[known_id][1], -inf)
            absent = candidate_decision(bank, table[absent_id][1], -inf)
            category, span = interval(known, absent, expected)
            categories[category] += 1
            if span is not None:
                spans.append(span)
        fixed = direct(spans, cal["thresholds"][arm])
        grid = max(direct(spans, theta) for theta in cfg["threshold_grid"])
        shared = sweep(spans)
        require(fixed == original[arm]["once"]["joint_exact_pair"] and sum(categories.values()) == ROWS,
                "count does not match original commitment")
        require(fixed <= grid <= shared <= len(spans) == categories["pair_feasible"], "ordered ceilings violated")
        by_arm[arm] = {
            "frozen_threshold_joint": fixed,
            "same_grid_best_joint": grid,
            "any_shared_threshold_best_joint": shared,
            "pair_specific_feasible": len(spans),
            "known_top_wrong_or_tied": categories["known_top_wrong_or_tied"],
            "known_confidence_nonpositive": categories["known_confidence_nonpositive"],
            "absent_at_least_known_confidence": categories["absent_at_least_known_confidence"],
        }
    return {"reference_aggregate_sha256": decision_pin, "source_receipt_sha256": source_pin,
            "pairs_per_arm": ROWS, "by_arm": by_arm}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-only", action="store_true")
    parser.add_argument("--calibration", nargs=5, metavar=("INDEX", "SOURCE", "WIRE", "GOLD", "SOURCE_PIN"))
    parser.add_argument("--held", nargs=5, metavar=("INDEX", "SOURCE", "WIRE", "GOLD", "SOURCE_PIN"))
    parser.add_argument("--cal-decision", type=Path)
    parser.add_argument("--held-decision", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    f = fixture()
    if args.fixture_only:
        require(not any((args.calibration, args.held, args.cal_decision, args.held_decision)), "fixture opens no roles")
        print(write(args.output, f, sync=True))
        return
    require(all((args.calibration, args.held, args.cal_decision, args.held_decision)), "both sealed roles required")
    cfg = plan()
    cal = verify_release(args.cal_decision, CAL_PIN, cfg)
    held = checked(args.held_decision, HELD_PIN)
    require(held["calibration_release_sha256"] == CAL_PIN and held["thresholds"] == cal["thresholds"],
            "original held release did not use the fixed thresholds")
    result = {
        "study": "kam-e237-onet-threshold-feasibility",
        "analysis_timing": "Exploratory after E220 original held aggregate",
        "native_rows_exported": False,
        "held_threshold_selected_for_deployment": False,
        "protocol_sha256": digest(Path(__file__).with_name("PROTOCOL.md")),
        "fixture": f,
        "calibration": role(args, "calibration", cal, CAL_PIN, cal, cfg),
        "held": role(args, "held", held, HELD_PIN, cal, cfg),
    }
    require(set(result["held"]["by_arm"]) == {key(x) for x in cfg["checkpoints"]}, "matched roster missing")
    print(write(args.output, result, sync=True))


if __name__ == "__main__":
    main()
