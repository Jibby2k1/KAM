"""Independent exhaustive cutoff, perturbation and report checks with generated scores."""
from argparse import Namespace
from itertools import combinations, product
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

import diagnose_e427 as e


def exhaustive_cutoff():
    trials, states, exact_tied = 0, set(), {False: 0, True: 0}

    def subsets(seq, minimum=0):
        return [set(ss) for size in range(minimum, len(seq) + 1) for ss in combinations(seq, size)]

    for n in range(1, 7):
        only = set(range(n))
        for score_tuple in product((-1., 0., 1.), repeat=n):
            # Independent stable sort uses source order for Python sorting ties.
            ranks = sorted(only, key=lambda i: score_tuple[i], reverse=True)
            for target in subsets(range(n), minimum=1):
                for rivals in subsets(sorted(only - target)):
                    result = e.cutoff(score_tuple, target, rivals)
                    truth = target <= set(ranks[:3])
                    assert result.complete == truth
                    if not truth and len(target) <= 3:
                        if result.tied_score:
                            exact_tied[False] += 1
                        if result.cutoff_exists:
                            # Independent deletion realizations preserve all remaining relative ranks.
                            background = only - (rivals | target)
                            blocked_r = not target <= set([x for x in ranks if x not in background][:3])
                            blocked_bg = not target <= set([x for x in ranks if x not in rivals][:3])
                            assert (blocked_r, blocked_bg) == {1: (True, False), 2: (False, True),
                                                              3: (True, True), 4: (False, False)}[result.code]
                    if truth and result.tied_score:
                        exact_tied[True] += 1
                    states.add(result.code)
                    trials += 1
    assert len(states) == 6 and min(exact_tied.values()) > 0
    return trials, exact_tied


def generated_panel():
    # Both endpoints share the same type/layout, and each has two exclusive keys.
    # Other rows create or remove full top-three feasibility independently of strict ordering.
    g = [{0, 1}, {2, 3}, {0, 1}, {2, 3}, {0, 1}, {2, 3}, {0, 1, 2, 3}]
    pools = np.tile([0, 1, 0, 1, 0, 1, 0], len(g)).astype(np.int8)
    sites = np.arange(len(g) + 1) * 7
    only_strict = [6., 5., 4., 3., 20., 19., 18.]
    only_complete = [10., 8., 9., 5., 4., 3., 2.]
    strict_and_complete = [10., 9., 8., 7., 1., 0., -1.]
    neither = [10., 3., 9., 5., 4., 7., 6.]
    gap_near = [4., 2.00000000001, 2., 1., 0., -1., -2.]

    def twin(values):
        return values + [*values[2:4], *values[:2], *values[4:]]

    # cosine states = 1,2,3 and true states = 3,3,0. The second true seed has
    # R>0 with a near-zero exact endpoint margin without changing the R state.
    cosine_row = twin(only_strict) + twin(only_complete) + twin(strict_and_complete) + neither
    true_row = twin(strict_and_complete) + twin(strict_and_complete) + twin(neither) + neither
    small_row = twin(gap_near) + twin(strict_and_complete) + twin(neither) + neither
    lexical_row = twin(only_complete) + twin(strict_and_complete) + twin(only_strict) + neither
    s = np.array([cosine_row, true_row, small_row, lexical_row], dtype=np.float64)
    r = e.parent.rank_rows(s, sites)
    pairs, groups = [(0, 1), (2, 3), (4, 5)], [0, 0, 1, 1, 1, 1, 2]
    return s, sites, r, g, groups, pairs, pools


def test_diagnostics():
    score, offsets, ranks, gold, groups, pairs, kinds = generated_panel()
    methods = {"frozen_cosine": [0], "true": [1, 2], "bm25": [3]}
    with patch.object(e.parent, "DRAWS", 64):
        out = e.diagnostics(score, offsets, ranks, gold, groups, pairs, kinds, methods)
    comparison = out["twin_joint_change_decomposition"]["by_seed"]
    assert comparison == [{
        "gains": {"both_bits_changed": 0, "C_changed_R_stayed_true": 1, "R_changed_C_stayed_true": 1},
        "losses": {"both_bits_changed": 1, "C_changed_R_stayed_true": 0, "R_changed_C_stayed_true": 0},
        "net_joint_cases": 1,
    }] * 2
    twins = out["twin_full_panel"]["per_method_seed_unit_sums"]
    assert twins["both_complete@3"]["frozen_cosine"] == [2]
    assert twins["strict_exclusive"]["frozen_cosine"] == [2]
    assert twins["strict_and_complete@3"]["true"] == [2, 2]
    assert twins["strict_relative_epsilon_1e-07"]["true"] == [2, 1]
    assert twins["strict_and_complete@3"]["bm25"] == [1]
    group = out["twin_exclusive_comparison_census"]
    assert group["same_type"]["comparisons_per_arm"] == group["cross_type"]["comparisons_per_arm"] == 12
    assert group["cross_type"]["by_method_seed_signed_counts"]["true"]["1e-07"][1][1] == 2
    ctr = out["type_only_control_exact_numerators"]
    assert ctr["twin_strict_exclusive"] == {"table_first": 0, "text_first": 0, "type_equal": 0}
    assert out["twins_within_query_paired_type_sensitivity"]["components"] == 2
    assert out["ordinary_over_three_slot_rows"] == 1
    # The ordinary census absorbs every nonrelevant offender into one background category.
    for row in out["ordinary_cutoff"]["seed_counts_by_method"]["true"]:
        assert row[1] == row[3] == row[4] == 0 and sum(row) == 7

    # Pure same-type comparisons leave the separate cross-type descriptive subset empty.
    with patch.object(e.parent, "DRAWS", 64):
        all_same = e.diagnostics(score, offsets, ranks, gold, groups, pairs, np.zeros_like(kinds), methods)
    q = all_same["twins_within_query_paired_type_sensitivity"]
    assert q["units"] == 0 and q["per_method_pooled_unit_means"]["cross_type"]["true"] is None
    assert q["true_against_each_control_paired"]["cross_type"]["bm25"] is None
    return out


def type_and_custody():
    records = [{"ordinal": i, "question": "fixture", "candidates": [
        {"ordinal": 0, "kind": "text", "zone": "pre"},
        {"ordinal": 1, "kind": "table", "zone": "table"},
    ]} for i in range(2)]
    blob = "\n".join(map(json.dumps, records))
    indptr = np.array([0, 2, 4])
    assert e.type_projection(io.StringIO(blob), indptr).tolist() == [0, 1, 0, 1]
    records[1]["candidates"][1]["ordinal"] = 0
    try:
        e.type_projection(map(json.dumps, records), indptr)
    except ValueError as error:
        assert str(error) == "type-ordinal-or-enum"
    else:
        raise AssertionError("wrong kind ordinal passed")
    with tempfile.TemporaryDirectory(prefix="e427-generated-") as tmp:
        source = Path(tmp) / "false-parent.json"
        source.write_text("{}")
        try:
            e.owner(Namespace(e424_aggregate=source))
        except ValueError as error:
            assert str(error) == "pinned-e424-parent"
        else:
            raise AssertionError("unverified parent passed")
        target = Path(tmp) / "fixture.safe.json"
        expected = {"generated": True}
        digest = e.parent.sealed_json(target, expected)
        assert e.parent.digest(target) == digest and json.loads(target.read_bytes()) == expected
        try:
            e.parent.sealed_json(target, expected)
        except FileExistsError:
            pass
        else:
            raise AssertionError("output replaced")


def main():
    result = test_diagnostics()
    type_and_custody()
    n, ties = exhaustive_cutoff()
    data = {
        "study": e.STUDY, "generated_only": True, "exact_exhaustive_cutoff_trials": n,
        "exact_score_cutoff_ties": {"complete_by_ordinal": ties[True], "blocked_by_ordinal": ties[False]},
        "all_six_cutoff_states_tested": True, "independent_rival_background_deletion": True,
        "strict_and_complete_transition_fixtures": True, "relative_margin_epsilon_change_fixture": True,
        "pure_type_only_zero_strict_fixture": True, "cartesian_type_comparison_census_fixture": True,
        "within_twin_paired_subset_and_empty_subset_tested": True,
        "twin_fixture_individual_fit_seeds": 2, "twin_joint_change": result["twin_joint_change_decomposition"],
        "projection_and_fail_closed_output_custody_tested": True,
    }
    print(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
