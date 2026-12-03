"""Generated E603 scorer, carrier custody and numerical controls."""

import argparse
from collections import Counter
from io import BytesIO
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from gauge_e603 import (ARMS, DIRECTION_SEED, GaugeStop, fisher, fixed_directions, probabilities,
                        run_all_arms, same_bits, scale_axis, score, stable_order)
import owner_e603 as owner


def rejected(thunk, wanted):
    try:
        thunk()
    except GaugeStop as error:
        assert str(error) == wanted, str(error)
        return
    raise AssertionError("expected generated stop")


def d_normalize(values):
    return (values/np.linalg.norm(values, axis=1, keepdims=True)).astype(np.float32)


def oracle_scores(q, k, ptr, matrices, legacy):
    return legacy.blind_scores(q, k, ptr, matrices)


def fixture(e580, e495):
    _, src = owner.import_e580(e580)
    core, _ = src.stock_source(e495)
    legacy = core[2]
    rng = np.random.Generator(np.random.PCG64(603191))
    dim = 16
    widths = [5, 6, 9, 11, 5, 7, 15, 12, 8, 10, 5, 11]
    requests, occurrences = len(widths), sum(widths)
    ptr = np.array([0]+list(np.cumsum(widths)), np.int64)
    qref = np.array([10, 0, 1, 2, 3, 9, 8, 7, 5, 4, 6, 0], np.int32)
    kref = np.repeat(np.arange(occurrences//2, dtype=np.int32), 2)
    q = d_normalize(rng.integers(-7, 8, size=(11, dim)))
    k = d_normalize(rng.integers(-7, 8, size=(len(np.unique(kref)), dim)))
    wires = {"query_reference": qref, "candidate_reference": kref, "candidate_indptr": ptr}
    # The archive has authentic member names for the mock opaque token arrays.
    # No member outside the three structural arrays is valid numeric input.
    raw = BytesIO()
    with ZipFile(raw, "w") as z:
        for record in sorted(src.TOKEN_FIELDS):
            payload = BytesIO()
            if record in wires:
                np.save(payload, wires[record], allow_pickle=False)
            else:
                payload.write(b"opaque fixture, a token payload here must never be decoded")
            z.writestr(record+".npy", payload.getvalue())
    ref = owner.read_refs(raw.getvalue(), src.TOKEN_FIELDS, requests, occurrences, 1 << 18)
    assert set(ref) == set(wires) and all(np.array_equal(ref[n], wires[n]) for n in wires)
    rejected(lambda: owner.read_refs(raw.getvalue(), src.TOKEN_FIELDS-{"candidate_kind"}, requests,
                                    occurrences, 1 << 18), "complete-token-archive-schema")
    rejected(lambda: owner.read_refs(raw.getvalue(), src.TOKEN_FIELDS, requests+1, occurrences, 1 << 18),
             "exact-structural-reference-type-and-size")
    frame = {"candidate_indptr": ptr, "candidate_reference": kref}
    x, keys, offsets = owner.materialize_refs(ref, frame, {"query": q, "passage": k}, requests,
                                             occurrences, 1200, Counter(widths))
    assert np.array_equal(x, q[qref]) and np.array_equal(keys, k[kref]) and np.array_equal(offsets, ptr)
    rejected(lambda: owner.materialize_refs(ref, {**frame, "candidate_reference": kref[::-1]},
                                            {"query": q, "passage": k}, requests,
                                            occurrences, 1200, Counter(widths)),
             "complete-same-archive-bank-geometry")
    rejected(lambda: owner.config_paths({"gold": "/never/read"}),
             "exact-label-free-input-paths")

    block = {}
    for name in legacy.MODEL_ORDER:
        values = rng.integers(-8, 9, size=(dim, dim)).astype(np.float64)/256
        block[name] = np.zeros_like(values) if name == "zero" else values
    native = oracle_scores(x, keys, ptr, block, legacy)
    saved = {k: native[k] for k in ARMS}
    rank = {k: stable_order(s, ptr) for k, s in saved.items()}
    matrices = {n: block[n] for n in ARMS}
    outputs = run_all_arms(x, keys, ptr, matrices, saved, rank)
    assert outputs["passed"] and all(a["baseline_full_bank_exact_scores"] == occurrences and
                                     a["baseline_banks_with_ties"] >= requests//2
                                     for a in outputs["arms"].values())
    cov_rows = [v["query_covariance"] for v in outputs["arms"].values()]
    assert all(a["original"]["entropy_effective_rank"] > 2. and a["gauge"]["entropy_effective_rank"] < 1.001
               and a["congruence_bitwise"] for a in cov_rows)
    assert all(r["secant_jvp_max_abs_score_error"] < 1e-11
               for v in outputs["arms"].values() for d in v["directions"].values() for r in d["radii"])

    normalized = x.astype(np.float64)
    plain = keys.astype(np.float64)
    assert not same_bits(score(scale_axis(normalized, 12), scale_axis(plain, 12), ptr), saved["zero"])
    changed = {**saved, "zero": saved["zero"].copy()}
    changed["zero"][0] = np.nextafter(changed["zero"][0], np.inf)
    rejected(lambda: run_all_arms(x, keys, ptr, matrices, changed, rank), "archived-raw-score-bits-miss")
    wrong_rank = {**rank, "zero": rank["zero"].copy()}
    wrong_rank["zero"][:2] = wrong_rank["zero"][:2][::-1]
    rejected(lambda: run_all_arms(x, keys, ptr, matrices, saved, wrong_rank), "archived-stable-rank-miss")
    signed = np.array([[0., -0.], [-0., 1.]], np.float64)
    assert same_bits(scale_axis(scale_axis(signed, 12), -12), signed)
    rejected(lambda: scale_axis(np.array([[np.finfo(np.float64).smallest_subnormal, 1.]], np.float64), -12),
             "gauge-operand-rescale-not-exactly-reversible")

    # Half the weighted all-pairs squared difference is independent of the implementation's mean.
    prob = probabilities(saved["zero"], ptr)
    axis = fixed_directions(dim)[0]
    derivative = 20.*plain[:, 0]*axis[0]
    variance = fisher(prob, derivative, ptr)
    for lo, hi, actual in zip(ptr[:-1], ptr[1:], variance, strict=True):
        weight = [F(float(j)) for j in prob[lo:hi]]
        grand = sum(weight)
        a = [F(float(xj)) for xj in derivative[lo:hi]]
        pairs = sum((weight[i]*weight[j]*(a[i]-a[j])**2
                     for i in range(len(a)) for j in range(i)), F(0))
        assert abs(actual-float(pairs/(grand*grand))) < 3e-13

    # Separate mission-independent short-bank and exact-zero duplicate carrier probe.
    short_x = np.array([[1., 0.], [0., 1.]], dtype=np.float32)
    short_k = np.array([[1., 0.], [0., 1.], [0., 1.]], dtype=np.float32)
    short_ptr = np.array([0, 1, 3], dtype=np.int64)
    no_effect = {arm: np.zeros((2, 2), dtype=np.float64) for arm in ARMS}
    shortscores = {arm: np.array([20., 20., 20.]) for arm in ARMS}
    shortorder = {arm: np.array([0, 0, 1], dtype=np.int32) for arm in ARMS}
    short = run_all_arms(short_x, short_k, short_ptr, no_effect, shortscores, shortorder)
    assert all(v["baseline_banks_with_ties"] == 1 and
               all(d["analytic_fisher"]["max"] == 0. for d in v["directions"].values())
               for v in short["arms"].values())
    return {"generated_only": True, "frozen_kernel_three_arms_checked": True,
            "requests": requests, "candidate_occurrences": occurrences, "tied_short_bank_check": True,
            "strict_stop_checks": 7, "nondual_negative_control": True,
            "covariance_changed_all_three_arms": True, "independent_exact_weighted_fisher_requests": requests,
            "no_real_data_or_labels": True, "direction_seed": DIRECTION_SEED,
            "original_e492_source_sha256": hashlib.sha256(Path(legacy.__file__).read_bytes()).hexdigest()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--e580-stage", type=Path, required=True)
    p.add_argument("--e495-stage", type=Path, required=True)
    a = p.parse_args()
    with threadpool_limits(limits=2):
        print(json.dumps(fixture(a.e580_stage, a.e495_stage), sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
