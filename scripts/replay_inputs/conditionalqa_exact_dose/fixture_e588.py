"""Independent Fraction arrangements and generated owner checks."""

from argparse import ArgumentParser
from copy import deepcopy
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
from random import Random

import numpy as np

from dose import METRICS, family_intervals, sweep
from owner_e588 import FIELDS, E581_RANK, admit_completed, arm_counts, bind_parent


def line(row, arm, i):
    a, b = Q(float(row[i])), Q(float(arm[i]))
    return a, b - a


def direct(row, gamma):
    x0, y0, x1, y1, (a, b) = row
    xx = [u + v * gamma for u, v in (line(x0, x1, i) for i in range(len(x0)))]
    yy = [u + v * gamma for u, v in (line(y0, y1, i) for i in range(len(y0)))]
    gx, gy = min(xx[i] for i in a) - max(xx[i] for i in b), min(yy[i] for i in b) - max(yy[i] for i in a)
    dd = [u - v for u, v in zip(xx, yy, strict=True)]
    gd = min(dd[i] for i in a) - max(dd[i] for i in b)
    return {"raw_strict": gx > 0 and gy > 0, "direction": gd > 0}


def breakpoints(row):
    """Derive every original score-line crossover, including irrelevant ones."""
    x0, y0, x1, y1, _ = row
    x = [line(x0, x1, i) for i in range(len(x0))]
    y = [line(y0, y1, i) for i in range(len(y0))]
    d = [(a - c, b - e) for (a, b), (c, e) in zip(x, y, strict=True)]
    for points in (x, y, d):
        for (a, b), (c, e) in product(points, repeat=2):
            if b != e:
                change = (c - a) / (b - e)
                if change >= 0:
                    yield change


def check_panel(rows):
    crossing = sorted({Q(0), Q(1), *(v for r in rows for v in breakpoints(r))})
    representatives = crossing + [(x+y)/2 for x, y in zip(crossing[:-1], crossing[1:], strict=True)]
    representatives.append(crossing[-1]+1)
    direct_counts = {g: {k: 0 for k in METRICS} for g in representatives}
    for row in rows:
        for g in representatives:
            vote = direct(row, g)
            for k in METRICS:
                direct_counts[g][k] += vote[k]
    intervals = [family_intervals(*r) for r in rows]
    report = {}
    for k in METRICS:
        witness, got = sweep([item[k] for item in intervals])
        assert sum(direct(r, witness)[k] for r in rows) == got["maximum_over_nonnegative_doses"]
        assert got["maximum_over_nonnegative_doses"] == max(x[k] for x in direct_counts.values())
        assert got["maximum_on_zero_to_one"] == max(x[k] for g, x in direct_counts.items() if g <= 1)
        assert got["maximum_at_one_or_above"] == max(x[k] for g, x in direct_counts.items() if g >= 1)
        assert all(sum(direct(r, Q(g))[k] for r in rows) == val
                   for g, val in got["exact_fixed_dose_counts"].items())
        report[k] = got["maximum_over_nonnegative_doses"]
    return report


def examples():
    ex = ({0}, {1})
    data = [
        ((-1., 0.), (0., 2.), (2., 0.), (0., -1.), ex),       # (1/3, 2/3) raw
        ((-2., 0.), (0., 2.), (1., 0.), (0., 1.), ex),        # (2/3, 2) raw
    ]
    assert check_panel(data) == {"direction": 2, "raw_strict": 1}
    edge = Q(2, 3)
    assert all(not direct(row, edge)["raw_strict"] for row in data)
    small = float.fromhex("0x0.0000000000001p-1022")
    far = ((-1., 0.), (0., 2.), (-1., -small), (0., 2.), ex)
    result = family_intervals(*far)
    assert result["raw_strict"].lower == Q(1 << 1074) and result["raw_strict"].upper is None
    witness, receipt = sweep([result["raw_strict"]])
    assert witness > (1 << 1074) and receipt["exact_fixed_dose_counts"]["8"] == 0
    check_panel([far, ((-0., +0.), (0., 0.), (0., 0.), (0., 0.), ex)])
    persistent = ((1., 0.), (0., 1.), (1., 0.), (0., 1.), ex)
    assert family_intervals(*persistent)["raw_strict"].zero_included
    return {"coincident_strict_crossing_at_two_thirds": True, "unbounded_beyond_float_range": True,
            "signed_zero_and_closed_origin": True, "different_direction_and_raw_ceiling": True}


def random_oracles():
    rng = Random(588109)
    cases = 0
    for _ in range(32):
        rows = []
        for __ in range(rng.randrange(3, 7)):
            n = rng.randrange(2, 7)
            values = tuple(tuple(rng.randint(-4, 4) / rng.choice((1, 2, 3)) for i in range(n))
                           for j in range(4))
            indices = list(range(n))
            rng.shuffle(indices)
            cut = rng.randrange(1, n)
            rows.append((*values, (set(indices[:cut]), set(indices[cut:]))))
        check_panel(rows)
        cases += len(rows)
    return cases


def independent_old_grade(grader):
    widths = (2, 3, 2, 3)
    ptr = np.array([0, 2, 5, 7, 10], dtype=np.int64)
    zero = np.array([-1., 0., 1., 2., -.1, 0., 2., 1., 0., -.1])
    deployed = np.array([2., 0., 1., 2., -.1, 0., -1., 1., 0., .9])
    pairs = [([0, 2], [{0}, {1}], ({0}, {1}), {}), ([1, 3], [{2,1}, {0,1}], ({2}, {0}), {})]
    assert tuple(np.diff(ptr)) == widths
    def parent_summary(vals):
        rows = [grader.row_exact(vals[ptr[i]:ptr[i+1]], vals[ptr[j]:ptr[j+1]], ex)
                for (i, j), _, ex, _ in pairs]
        return {k: sum(bool(r[k]) for r in rows)/len(rows) for k in FIELDS}
    result = arm_counts(grader, zero, deployed, ptr, pairs, parent_summary(zero), parent_summary(deployed))
    assert result["metrics"]["raw_strict"]["maximum_over_nonnegative_doses"] >= 1
    bad = parent_summary(deployed)
    bad["direction"] = 1 - bad["direction"] if bad["direction"] != .5 else .75
    try:
        arm_counts(grader, zero, deployed, ptr, pairs, parent_summary(zero), bad)
    except ValueError as err:
        assert str(err) == "e588-absolute-e581-endpoint-registered-replay"
    else:
        raise AssertionError("bad archived baseline accepted")
    return True


def admission_fixture(c, grader, source):
    n = 401
    calibration_pin, handoff_pin = "a"*64, "b"*64
    config = {k: "present" for k in grader.COMMON | grader.HELD_EXTRAS}
    config.update({"rank_sha256": E581_RANK, "calibration_sha256": calibration_pin, "handoff_sha256": handoff_pin})
    original = {
        **source, "study": c.GRADE, "role": c.HELD, "phase": "held", "status": "complete",
        "source_safe_sha256": c.E570, "handoff_sha256": handoff_pin, "rank_sha256": E581_RANK,
        "calibration_sha256": calibration_pin, "fit_sha256": c.FIT, "matrix_sha256": c.MATRICES,
        "rank_native_exact_dyadic_stored_score_direction": True,
        "gold_opened_only_after_complete_rank_authentication": True,
        "pairs": n, "endpoints": 2*n, "strong_pairs": 374, "original_publisher_test_opened": False,
        "owner_rows_emitted": False, "no_label_conditioned_capacity_oracles": True,
        "aggregate": {"pairs": n, "endpoints": 2*n, "primary_direction_passed": False,
                      "overall_practical_transfer_gate_passed": False,
                      "arms": {k: {"direction": z/n} for k, z in (("directional",214),("swapped",214),("ordinary",215))},
                      "paired_comparisons": [{"arm": "directional", "comparator": name, "metric": "direction",
                                              "practical_5pp_ruled_out": True, "gate_passed": False}
                                              for name in ("ordinary", "swapped")]},
    }
    assert admit_completed(c, grader, source, config, original) == original["aggregate"]
    for key, value in (("status", "pending"), ("rank_sha256", "0"*64),
                       ("role", "official-development")):
        changed = deepcopy(original)
        changed[key] = value
        try:
            admit_completed(c, grader, source, config, changed)
        except ValueError as err:
            assert str(err) == "e588-completed-original-held-grade"
        else:
            raise AssertionError("bad parent scope accepted")
    return 3


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--e581-stage", type=Path, required=True)
    a = p.parse_args()
    c, grader, phase = bind_parent(a.e581_stage)
    facts = {"examples": examples(), "random_oracle_panels": 32, "random_oracle_twins": random_oracles(),
             "e581_original_generated_endpoint_grade_exact": independent_old_grade(grader),
             "generated_parent_stage_rejection_cases": admission_fixture(c, grader, phase),
             "archived_native_keys_or_scores_opened": False}
    print(json.dumps(facts, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
