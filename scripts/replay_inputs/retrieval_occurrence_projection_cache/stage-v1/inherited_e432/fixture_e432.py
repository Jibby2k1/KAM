"""Independent generated exact arithmetic, shape and gate fixtures."""
from fractions import Fraction
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

import benchmark_e432 as e
import torch


def scalar_dot(left, right):
    return sum(Fraction(float(a)) * Fraction(float(b)) for a, b in zip(left, right) if a and b)


def exact_oracle(case):
    c = case.corpus
    residual_q = [[scalar_dot(q, case.u[:, j]) for j in range(e.RANK)] for q in c.query_vectors]
    residual_k = [[scalar_dot(k, case.v[:, j]) for j in range(e.RANK)] for k in c.key_vectors]
    ordered, expected = [], []
    for row, (lo, hi) in enumerate(zip(c.offsets[:-1], c.offsets[1:], strict=True)):
        a = c.qref[row]
        row_scores = []
        for b in c.kref[lo:hi]:
            cosine = scalar_dot(c.query_vectors[a], c.key_vectors[b])
            residual = sum(x * y for x, y in zip(residual_q[a], residual_k[b], strict=True))
            row_scores.append(20 * (cosine + residual))
        ordered.extend(sorted(range(len(row_scores)), key=lambda j: (-row_scores[j], j)))
        expected.extend(row_scores)
    return np.array(expected, np.float32), np.array(ordered, np.int32)


def check_corner_gates():
    stock = np.array([5., 4., 3., 2., 1.], dtype=np.float32)
    offsets = np.array([0, 5], dtype=np.int64)
    r = np.arange(5, dtype=np.int32)
    target = SimpleNamespace(offsets=offsets)
    near = stock.copy()
    near[4] = np.nextafter(near[4], np.float32(2.))
    p = e.parity((stock, r), (near, r), target)
    assert not p["raw_score_bits_exact"] and p["exact_full_stable_ranks"] and p["exact_ordered_top3"]
    near[4] = 2.5
    tail_ranks = np.array([0, 1, 2, 4, 3], dtype=np.int32)
    p = e.parity((stock, r), (near, tail_ranks), target)
    assert not p["raw_score_bits_exact"] and not p["exact_full_stable_ranks"] and p["exact_ordered_top3"]
    near[4] = 4.5
    top_ranks = np.array([0, 4, 1, 2, 3], dtype=np.int32)
    p = e.parity((stock, r), (near, top_ranks), target)
    assert not p["exact_ordered_top3"] and p["exact_top1"]
    a = np.array([0.], np.float32)
    b = np.array([-0.], np.float32)
    ids = np.array([0], np.int32)
    bits = e.parity((a, ids), (b, ids), SimpleNamespace(offsets=np.array([0, 1], np.int64)))
    assert bits["same_numeric_but_different_bits"] == 1 and bits["exact_ordered_top3"]
    assert e.break_even(2., 4.) == 3 and e.break_even(2., 3.) == 2
    assert e.break_even(2., -1.) == 0 and e.break_even(0., 0.) is None and e.break_even(-2., 4.) is None


def verify_owner_abi(case):
    data = {"query_vectors": case.corpus.query_vectors, "key_vectors": case.corpus.key_vectors,
            "qref": case.corpus.qref, "kref": case.corpus.kref, "offsets": case.corpus.offsets,
            "kinds": case.corpus.kinds, "u": case.u, "v": case.v}
    sink = BytesIO()
    np.savez(sink, **data)
    with tempfile.TemporaryDirectory(prefix="generated-e432-") as tmp:
        path = Path(tmp).resolve() / "case.npz"
        private_fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(private_fd, "wb") as f:
            f.write(sink.getvalue())
        got = e.owner_case(path, e.sha(sink.getvalue()))
        assert got.case_sha256 == case.case_sha256
        assert got.original_private_path_opened
        try:
            e.owner_case(path, "0" * 64)
        except ValueError as exc:
            assert str(exc) == "input-digest-or-width"
        else:
            raise AssertionError("bad case hash accepted")
        try:
            e.input_case(data | {"qref": data["qref"].astype(np.int64)}, "owner-numeric", True)
        except ValueError as exc:
            assert str(exc) == "case-ragged-reference-geometry"
        else:
            raise AssertionError("bad occurrence coordinate width accepted")
        try:
            e.input_case(data | {"labels": np.zeros(3, np.int32)}, "owner-numeric", True)
        except ValueError as exc:
            assert str(exc) == "case-input-roster"
        else:
            raise AssertionError("labels crossed ABI")


def main():
    e.original.torch_policy()
    device = torch.device("cpu")
    assert e.torch.get_num_threads() == 1 and not e.torch.backends.cuda.matmul.allow_tf32
    results = {}
    for name in e.CASES:
        case = e.generated_case(name)
        if name == e.CASES[0]:
            resident = e.Resident(case, device)
            stock = resident.score_and_rank("stock")
            cached = resident.score_and_rank("cached", resident.build())
            reference = exact_oracle(case)
            assert e.repeated(reference, stock) and e.repeated(reference, cached)
            assert e.parity(stock, cached, case.corpus)["tie_census"]["stock_queries_with_ties"] > 0
            verify_owner_abi(case)
        if name == "contractnli-like":
            runs = case.corpus.offsets
            for j in range(0, len(runs) - 1, 2):
                a, b, c = runs[j:j + 3]
                assert np.array_equal(case.corpus.kref[a:b], case.corpus.kref[b:c])
            assert not case.corpus.kinds.any()
        row = e.run(case, device, brackets=2)
        assert row["decision"]["cold_and_warm_all_per_lane_repeat"]
        expected_bytes = (len(case.corpus.query_vectors) + len(case.corpus.key_vectors)) * e.RANK * 4
        assert row["cold"]["cached"]["logical_cache_bytes"] == expected_bytes
        assert row["cold"]["stock"]["logical_cache_bytes"] == 0
        assert all(x["cuda_event_ms"] is None and x["wall_ms"] > 0. for x in row["warm_order"])
        assert all(x["allocator_warmed_scope"] is None for x in row["cold"].values())
        assert [x["lane"] for x in row["warm_order"]] == ["stock", "cached", "cached", "stock",
                                                         "cached", "stock", "stock", "cached"]
        results[name] = {"canonical_case_sha256": case.case_sha256, "case_geometry": row["case_geometry"],
                         "bit_mismatches": row["decision"]["score_bit_mismatch_occurrences"],
                         "full_query_rank_mismatches": row["decision"]["queries_with_any_full_rank_disagreement"],
                         "ordered_top3_query_mismatches": row["decision"]["queries_with_any_ordered_top3_disagreement"],
                         "logical_cache_bytes": expected_bytes}
    check_corner_gates()
    print(json.dumps({"study": e.STUDY, "generated_only": True, "cpu_runtime": str(torch.__version__),
                      "independent_dyadic_exact_reference": True, "generated_profiles": results,
                      "same_tie_source_ordinal_after_duplicate_gathers": True,
                      "short_rows_and_tail_batch_preserved": True, "independent_exactness_gates_tested": True,
                      "signed_zero_drift_detected": True, "rational_amortization_bound_cases": True,
                      "owner_numeric_only_scope_and_digest_checked": True},
                     sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
