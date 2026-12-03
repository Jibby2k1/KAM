"""Exact rational checks of outward enclosures with generated data only."""

from fractions import Fraction as F
from itertools import product
import argparse
from copy import deepcopy
import json
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

import certificate_e599 as m
import owner_e599 as owner
from verify_aggregate_e599 import verify


def panel(queries, banks, signs):
    q = np.asarray(queries, dtype=np.float32).astype(np.float64)
    widths = np.array([len(bank) for bank in banks], dtype=np.int64)
    return SimpleNamespace(q=q, dims=q.shape[1], starts=np.r_[0, np.cumsum(widths)],
                           groups=np.repeat(np.arange(len(q)), widths),
                           signs=np.concatenate(signs).astype(np.int8),
                           source_keys=np.concatenate(banks).astype(np.float32))


def exact_contractions(p, weights):
    result = [[F() for _ in range(p.dims)] for _ in range(p.dims)]
    total, stock = int(weights.sum()), F()
    j = 0
    for row, lo, hi in zip(p.q, p.starts[:-1], p.starts[1:], strict=True):
        pos = [k for k in range(lo, hi) if p.signs[k] > 0]
        neg = [k for k in range(lo, hi) if p.signs[k] < 0]
        for a, b in product(pos, neg):
            normalized = F(int(weights[j]), total)
            for x, y in product(range(p.dims), repeat=2):
                delta = F(float(p.source_keys[a, y])) - F(float(p.source_keys[b, y]))
                result[x][y] += normalized * F(float(row[x])) * delta
            stock += normalized * sum(
                F(float(row[x])) * (F(float(p.source_keys[a, x])) - F(float(p.source_keys[b, x])))
                for x in range(p.dims))
            j += 1
    assert j == len(weights)
    assert stock == sum(result[i][i] for i in range(p.dims))
    return result, stock


def check_interval(interval, exact):
    for i, j in product(range(len(exact)), repeat=2):
        l, u = F(float(interval[0][i, j])), F(float(interval[1][i, j]))
        assert l <= exact[i][j] <= u, (i, j, l, exact[i][j], u)


def exact_input_examples():
    tiny = np.nextafter(np.float32(0), np.float32(1), dtype=np.float32)
    p = panel([[1, -tiny, .25], [.75, -.75, tiny], [.5, .5, -.25]],
              [[[.75, .5, tiny], [-.25, .25, 0], [.625, .25, 0], [-.5, .125, -tiny]],
               [[-.25, .1, 0], [.75, -.5, .25]],
               [[.625, .25, 0], [-.5, .125, -tiny], [.75, .5, tiny]]],
              [[1, 1, -1, -1], [-1, 1], [1, -1, 1]])
    study = m.Study(p)
    assert study.m == 7
    trials = [np.ones(7, np.int64), np.array([m.MAX_WEIGHT, 1, 87, 42, 128, 0, 3200], np.int64),
              np.array([0, 1, 0, 0, 0, 0, 0], np.int64)]
    for t in trials:
        source, trace = exact_contractions(p, t)
        measured = study.exact_c(t, perf_counter() + 10.)
        check_interval(measured, source)
        assert trace <= F(float(m.o.sum_out(np.diag(measured[1]), 0, True)))
    return {"contraction_weight_cases": len(trials), "exact_source_matrix_entries": 27,
            "fp32_subnormal_cancellation": True, "direct_baseline_matches_trace": True}


def rational_spectrum():
    # Exact rational right rotation; singular values remain known independently of NumPy.
    s = (F(3), F(1), F(1, 4), F(0))
    v = [[F(3, 5), F(-4, 5), F(0), F(0)], [F(4, 5), F(3, 5), F(0), F(0)],
         [F(0), F(0), F(1), F(0)], [F(0), F(0), F(0), F(1)]]
    assert all(sum(v[i][j] * v[k][j] for j in range(4)) == (i == k) for i, k in product(range(4), repeat=2))
    exact = [[s[i] * v[j][i] for j in range(4)] for i in range(4)]
    center = np.asarray(exact, dtype=np.float64)
    bounds = m.o.lower(center), m.o.upper(center)
    check_interval(bounds, exact)
    good, diag = m.energy_caps(bounds, perf_counter() + 10.)
    assert diag is not None
    with patch.object(np.linalg, "eigh", return_value=(np.arange(4, dtype=np.float64), np.eye(4) * .75)):
        adverse, err = m.energy_caps(bounds, perf_counter() + 10.)
    assert err is not None and max(err) > 1.
    with patch.object(np.linalg, "eigh", side_effect=np.linalg.LinAlgError("fixture")):
        fallback, _ = m.energy_caps(bounds, perf_counter() + 10.)
    active = 0
    for k in m.RANKS:
        r = len(s) if k == "full" else min(k, len(s))
        upper = sum(x*x for x in s[:r])
        assert all(upper <= F(caps[str(k)][0]) for caps in (good, adverse, fallback))
        assert F(good[str(k)][0]) - upper < F(1, 100_000)
        active += good[str(k)][1] == "verified-gram-clipping"
    assert active == 2
    return {"rank_rows_independently_exact": len(m.RANKS), "tight_gram_rows": active,
            "intentionally_wrong_spectrum_stays_conservative": True,
            "no_eigen_result_uses_safe_frobenius": True}


def floor_examples():
    p = panel([[1, 0], [0, 1]], [[[0, 0], [1, 0]], [[0, 0], [0, 1]]], [[1, -1], [1, -1]])
    result = m.analyze(p)
    assert len(result["verified_witnesses"]) == 7
    limits = result["strict_necessary_frobenius_norm_by_floor_and_rank"]
    for gamma in m.FLOORS:
        for k in m.RANKS:
            chosen = limits[str(gamma)][str(k)]
            rank = 1 if k == 1 else 2
            actual = (gamma + 1)**2 / F(rank, 4)
            declared = F(chosen["strict_frobenius_norm_lower"])
            squared_checked = F(chosen["weighted_deficit_lower_exact"])**2 / F(float.fromhex(chosen["energy_upper_binary64_hex"]))
            assert declared**2 < squared_checked <= actual
            assert declared**2 > actual - F(1, 10_000)
    assert m.strict_ticks(F(1, 2), .25) == 10**12 - 1
    assert m.strict_ticks(F(0), .25) == m.strict_ticks(F(-1), .25) == m.strict_ticks(F(1), 0.) == 0
    assert verify(result) == 24
    altered = deepcopy(result)
    altered["strict_necessary_frobenius_norm_by_floor_and_rank"]["0"]["1"]["bound_ticks_1e_12"] += 1
    try:
        verify(altered)
    except ValueError:
        pass
    else:
        raise AssertionError("unsafe aggregate upward rounding was accepted")
    return {"positive_floor_by_rank_cases": 24, "exact_equality_excluded_from_strict_norm_size": True,
            "zero_deficit_or_energy_unresolved": True, "quantized_trial_roster": len(result["verified_witnesses"]),
            "aggregate_arithmetic_replayed_and_upward_tamper_rejected": True}


def invalid_ancestor_cannot_open_keys():
    def never(*_a, **_b):
        raise AssertionError("feature/key access under failed custody")
    loader = SimpleNamespace(
        authenticate_grade=lambda *a: ({}, {"source_pins": {"x": "original"}}, None, {}, False),
        features=never,
    )
    common = SimpleNamespace(record=never)
    try:
        owner.source_twins(loader, common, None, None, None, {}, {"e572_role_source_pins": {"x": "modified"}})
    except ValueError as error:
        assert str(error) == "e599-same_committed_feature_roster_before_gold"
    else:
        raise AssertionError("changed parent feature commitment accepted")


def invalid_weight():
    p = panel([[1]], [[[1], [0]]], [[1, -1]])
    study = m.Study(p)
    for bad in (np.array([-1], dtype=np.int64), np.array([m.MAX_WEIGHT+1], dtype=np.int64),
                np.array([0], dtype=np.int64), np.array([1.], dtype=np.float64)):
        try:
            study.exact_c(bad, perf_counter() + 2.)
        except ValueError:
            continue
        raise AssertionError("invalid multiplier accepted")


def width_profile():
    rng = np.random.default_rng(599673)
    q = rng.standard_normal((802, 384), dtype=np.float32)
    k = rng.standard_normal((802, 10, 384), dtype=np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    k /= np.linalg.norm(k, axis=2, keepdims=True)
    start = perf_counter()
    res = m.analyze(panel(q, k, [[1]*5+[-1]*5]*802))
    return {"generated_only": True, "profile_seconds": perf_counter() - start,
            "endpoints": res["endpoints"], "feature_width": res["matrix_dimensions"],
            "comparison_occurrences": res["registered_signed_comparisons"],
            "verified_trials": len(res["verified_witnesses"])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--width-profile", action="store_true")
    args = p.parse_args()
    with threadpool_limits(limits=2):
        if args.width_profile:
            out = width_profile()
        else:
            invalid_weight()
            invalid_ancestor_cannot_open_keys()
            out = {"generated_only": True, "invalid_weights_rejected": 4,
                   "mismatched_parent_feature_commitment_rejected_before_keys": True,
                   "contraction": exact_input_examples(),
                   "spectral": rational_spectrum(), "floor": floor_examples()}
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
