"""Generated Fraction and actual inherited solver checks for E589."""

from argparse import ArgumentParser
from fractions import Fraction
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

import capacity_e589 as study
import owner_e589 as owner


def tiny_twins(module):
    q = np.eye(4, dtype=np.float32)[:2]
    first = [[1, 0, 0, 0], [0, 1, 0, 0]]
    A = module.Twin
    return (
        A(q, np.array(first + [[0, 0, 1, 0]] * 6, dtype=np.float32), ({0}, {1})),
        A(q, np.array(first + [[3, 0, 0, 1], [0, 3, 0, 1]] * 5, dtype=np.float32), ({0}, {1})),
        A(q, np.array(first + [[4, 0, 0, 2], [0, 4, 0, 2]] * 5, dtype=np.float32), ({0}, {1})),
        A(q, np.array(first + [[0, 0, 0, 0]] * 5, dtype=np.float32), ({0, 2, 3, 4, 5, 6}, {1, 2, 3, 4, 5, 6})),
        A(q, np.array(first + [[0, 0, 0, 0]], dtype=np.float32), ({0, 2}, {1, 2})),
    )


def independent(twins, wire):
    numerator, denominator, _ = wire
    w = [[Fraction(int(x), denominator) + (i == j) for j, x in enumerate(row)] for i, row in enumerate(numerator)]
    strict, complete = [], []
    for twin in twins:
        a, b = map(set, twin.support)
        exclusive = a - b, b - a
        row = []
        for slot, query in enumerate(twin.queries):
            s = [sum(Fraction(float(query[i])) * w[i][j] * Fraction(float(key[j]))
                     for i in range(len(query)) for j in range(len(query))) for key in twin.keys]
            higher = all(s[i] > s[j] for i in exclusive[slot] for j in exclusive[1 - slot])
            ranked = sorted(range(len(s)), key=lambda j: (-s[j], j))
            row.append((higher, twin.support[slot] <= set(ranked[:5])))
        strict.append(all(pair[0] for pair in row))
        complete.append(all(pair[1] for pair in row))
    return tuple(strict), tuple(complete)


def rejects(fn, code):
    try:
        fn()
    except ValueError as error:
        assert str(error) == "e589-" + code, str(error)
    else:
        raise AssertionError(code)


def test(args):
    parent, core, _ = owner.load_sources(args.e583_source, args.e514_source, args.e501_source,
                                         args.e506_source, args.e510_source)
    exact = core.old.exact
    twins = tiny_twins(parent.work)
    _, panel, _ = parent.work.panels(twins, exact, core.old.inherited)
    stop = perf_counter() + 30
    source = core.ExactSource(panel, stop)
    zero = np.zeros((4, 4), dtype=np.float64)
    unrelated = zero.copy()
    unrelated[:2, 2:] = [10, -10]
    admissible = zero.copy()
    admissible[:2, 3] = -10
    exact_direct_count = 0
    for matrix, expected in ((zero, 2), (unrelated, 3), (admissible, 4)):
        wire = exact.residual_wire(matrix)
        scores = source.scores(wire, stop)
        mask = study.complete_mask(panel, scores, core, stop, full_sort=True)
        all_raw, br = independent(twins, wire)
        assert all(all_raw) and mask == br and sum(mask) == expected
        exact_direct_count += 1
    assert study.background([0, 10, 9, 9, 9, 9, 8], (0,), 5, "slack", 8) == [5, 6]
    assert study.background([0, 10, 9, 9, 9, 9, 8], (0,), 5, "frontier", 8) == [1, 2, 3, 4, 5, 6]
    assert study.background([0] * 7, (0, 1, 2, 4, 5), 5, "slack", 8) == [3, 6]
    for values, truth in (([0, 0, 0, 0, 0, 0], True), ([0, 0, 0, 0, 0, 1], False)):
        # The exact score tie at gold ordinal 4 is won against the later ordinal, unlike a larger score.
        row = core.exact_endpoint(values, (4,), (5,), {4}, full_sort=True)
        assert row[2] is truth
    raw_search = parent.work.proposal
    raw_candidate, _ = raw_search(panel, core.old, exact, stop)
    wire = exact.residual_wire(raw_candidate)
    certificate = parent.work.exact_candidate(panel, wire, exact, core.old.inherited, stop)
    prior = {"status": "exact_full_roster_certificate", **certificate}
    wrong = {**prior, "exact_raw_minimum_gap": "0"}
    rejects(lambda: study.run(twins, wrong, parent.work, core), "exact_registered_parent_certificate_replay")

    # Higher joint count from an inadmissible proposal cannot replace an incumbent it harms.
    with patch.object(core, "proposal", return_value=(unrelated, {})):
        injured = study.run(twins, prior, parent.work, core)
    assert injured["selection"] == "e583-regenerated-incumbent"
    assert any(x["complete_pairs"] > 2 and not x["eligible"] and x["incumbent_complete_pairs_retained"] < 2
               for x in injured["blends"])
    with patch.object(core, "proposal", return_value=(admissible, {})):
        repaired = study.run(twins, prior, parent.work, core)
    assert repaired["status"] == "strict_capacity_improvement_exact"
    assert repaired["final"]["exact_raw_strict_pairs"] == 5
    assert repaired["final"]["exact_raw_strict_and_complete5_pairs"] == 4
    assert repaired["incumbent_complete_pairs_retained"] == 2
    assert repaired["selected_residual_sha256"] == exact.residual_wire(admissible)[2]
    searched = study.run(twins, prior, parent.work, core)
    assert searched["status"] == "strict_capacity_improvement_exact", searched["status"]
    assert searched["final"]["exact_raw_strict_and_complete5_pairs"] == 4
    assert searched["historical_exact_certificate_replayed"]
    return {
        "generated_only": True, "fraction_direct_full_inventory_panels": exact_direct_count,
        "original_pairs": 5, "cardinality_eligible_pairs": 4,
        "initial_exact_complete_pairs": 2, "final_exact_complete_pairs": 4,
        "incumbent_complete_pairs_retained": 2, "raw_strict_pairs_retained": 5,
        "exact_stable_ordinal_edge_controls_pass": True, "mismatched_parent_certificate_rejected": True,
        "larger_but_incumbent_injuring_exact_proposal_rejected": True,
        "inherited_search_and_both_independent_certifiers_pass": True,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("e583-source", "e514-source", "e501-source", "e506-source", "e510-source"):
        parser.add_argument("--" + key, type=Path, required=True)
    with threadpool_limits(limits=2):
        result = test(parser.parse_args())
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
