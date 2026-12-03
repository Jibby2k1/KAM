"""Generated independent matched-geometry, quota and owner-boundary fixtures."""

from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import sys

import numpy as np
from threadpoolctl import threadpool_limits

import geometry_e525 as work
import owner_e525 as owner


def tiny_cases(positive=True):
    unit = np.eye(3, dtype=np.float64)
    cases = [work.Case(f"anchor-{i}", True, (2, 2), 1, 12, unit[i], unit[i]) for i in range(2)]
    ids = [f"fresh-{i}" for i in range(18)]
    order = sorted(ids, key=lambda z: work.stable("reserve", z))
    reserved = set(order[:4])
    hash_first = set(sorted(order[4:], key=lambda z: work.stable("selection", z))[:4])
    for i, component in enumerate(ids):
        if positive:
            query = unit[i % 2]
            lifted = unit[(i + (component not in hash_first)) % 2]
        else:
            query = lifted = unit[0]
        cases.append(work.Case(component, False, (2, 2), 1, 12, query, lifted))
    assert is_even_and_odd(reserved)
    return cases


def is_even_and_odd(ids):
    return {int(s.partition("-")[2]) % 2 for s in ids} == {0, 1}


def controlled():
    source = tiny_cases()
    positive = work.run(source, anchors=2, new=18, slots=4, reserve=4)
    neg = work.run(tiny_cases(positive=False), anchors=2, new=18, slots=4, reserve=4)
    cap = work.run([replace(source[0], width=209), *source[1:]], anchors=2, new=18, slots=4, reserve=4)
    with_wide_new = [*source[:9], replace(source[9], width=209), *source[10:]]
    new_drop = work.run(with_wide_new, anchors=2, new=18, slots=4, reserve=4)
    assert positive["geometry_manipulation_admitted"] and positive["joint_vs_hash_projected_lift_residual_reduction"] > .9
    assert not neg["geometry_manipulation_admitted"] and abs(neg["joint_vs_hash_projected_lift_residual_reduction"]) < 1e-12
    assert cap["decision"] == "fixed_common_anchor_width_cap_stop" and cap["attrition"]["anchor_width_above_fixed_maximum"] == 1
    assert new_drop["attrition"]["new_width_above_fixed_maximum"] == 1
    assert result_shape(positive, 2, 4) and result_shape(neg, 2, 4)
    assert not positive["within_query_attribution_unresolved_due_to_query_residual_mismatch"]
    assert positive["independent_selected_pivot_audits"]["lift"]["maximum_full_pivot_abs_disagreement"] < 1e-12
    return {
        "controlled_same_query_space_lift_gain": positive["joint_vs_hash_projected_lift_residual_reduction"],
        "controlled_equivalent_geometry_no_gain": neg["joint_vs_hash_projected_lift_residual_reduction"],
        "width_cap_stop_and_new_prefilter": True,
        "independent_pivot_max_error": positive["independent_selected_pivot_audits"]["lift"]["maximum_full_pivot_abs_disagreement"],
        "positive_and_null_fixture_roles_generated": True,
    }


def result_shape(result, anchors, slots):
    report = result["full_selector_reports"]
    return result["identical_exact_ordered_stratum_quota_verified"] and all(
        record["total_structural_groups_with_anchors"] == anchors + slots and
        record["total_endpoints"] == 2 * (anchors + slots) for record in report.values())


def exact_quota_and_factorized():
    caps = {(2, 2, 1, 32, 0): 7, (2, 3, 1, 64, 0): 3, (1, 1, 0, 32, 1): 2, (1, 1, 0, 128, 0): 0}
    got = work.quota(caps, 6)
    assert sorted(got.values()) in ([1, 1, 4], [1, 2, 3])
    assert sum(got.values()) == 6 and all(v <= caps[k] for k, v in got.items())
    x = np.array([[1., 0.], [0., 1.], [1., 1.], [-1., .5], [2., -1.]])
    y = np.array([[.5, 1.], [-1., 1.], [-1., 0.], [1., -1.], [1., 1.]])
    lift = np.stack([np.outer(a, b).ravel() for a, b in zip(x, y, strict=True)])
    gram = (x @ x.T) * (y @ y.T)
    assert np.array_equal(gram, lift @ lift.T)
    for k in [0, 1, 2]:
        wanted = [0, 1, 2][:k + 1]
        probes = [3, 4]
        lhs = np.diag(work.conditional(gram, wanted, probes))
        explicit = lift[wanted]
        coefficient = np.linalg.solve(explicit.T @ explicit + work.RIDGE * np.eye(lift.shape[1]), lift[probes].T)
        rhs = work.RIDGE * np.sum(lift[probes].T * coefficient, axis=0)
        assert np.max(np.abs(lhs - rhs)) < 1e-10
    return {"exact_factorized_gram_matches_explicit_lift": True, "independent_primal_audit": 3, "quota_integer_counts": True}


def hook_fixture(parent_path, ancestors_path):
    exact_parent = owner.bind_parent(parent_path)
    exact_parent.modules(ancestors_path)
    source = SimpleNamespace(ROWS=5600, COMPONENTS=2533)
    counter = Counter()

    def called(*args):
        counter["once"] += 1
        return ("new-fixture",), {"count": 1}

    source.census = called
    parent = SimpleNamespace(broader=source, replay_fit=None)
    def replay(p, m, cfg):
        _, counts = parent.broader.census("fit-corpus", "physical-source", "group-values",
                                         "question-ids", "inventory-proofs", "sorting-key", ("anchor-fixture",))
        return counts, "fixed-digest", {"fit-artifact": "sealed"}

    parent.replay_fit = replay
    safe = {"census": {"count": 1}, "new_private_fit_pair_coordinate_commitment_sha256": "fixed-digest",
            "fit_only_bindings": {"fit-artifact": "sealed"}}
    got, bindings = owner.extract_exact_replay(parent, None, None, None, safe)
    assert got == ("fit-corpus", ("new-fixture",), ("anchor-fixture",)) and bindings == safe["fit_only_bindings"]
    assert parent.broader is source and counter == {"once": 1}
    try:
        owner.extract_exact_replay(parent, None, None, None, dict(safe, census={"count": 2}))
    except ValueError as exc:
        assert str(exc) == "e525-bitwise-e509-complete-census-and-commitments"
    else:
        raise AssertionError("incorrect inherited commitments accepted")
    assert parent.broader is source
    return {"exact_e509_and_e476_public_source_pins_verified": True,
            "owner_capture_hook_unchanged_parent_and_failed_receipt_guard": True}


def stress():
    rng = np.random.default_rng(525013)
    cases = []
    start = perf_counter()
    for i in range(work.ANCHORS + work.NEW):
        arities = ((3, 2), (2, 2), (3, 3), (4, 3), (4, 4))
        a = arities[i % len(arities)]
        common = i % 2
        width = (22, 42, 84, 140)[i % 4]
        query, key = rng.normal(size=(2, 384)).astype(np.float64)
        cases.append(work.Case(f"outer-{i}", i < work.ANCHORS, a, common, width, query, key))
    actual = work.run(cases)
    assert result_shape(actual, work.ANCHORS, work.SLOTS)
    assert actual["reserved_fit_only_groups"] == work.RESERVE
    assert all(row["selected_pivots_independent_cholesky_checks"] == work.SLOTS
               for row in actual["independent_selected_pivot_audits"].values())
    return {"total_cases": len(cases), "width": 384, "slots_per_arm": work.SLOTS, "audit_reserve": work.RESERVE,
            "geometry_hit": actual["geometry_manipulation_admitted"], "seconds": perf_counter() - start}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("fixture_e525.py E509_SOURCE E476_SOURCE")
    with threadpool_limits(limits=2):
        values = {"generated_only": True, "passed": True, "controlled": controlled(), "independent": exact_quota_and_factorized(),
                  "owner_boundary": hook_fixture(*[Path(v).resolve(strict=True) for v in sys.argv[1:]]), "stress": stress()}
    print(json.dumps(values, sort_keys=True, indent=2, allow_nan=False))
