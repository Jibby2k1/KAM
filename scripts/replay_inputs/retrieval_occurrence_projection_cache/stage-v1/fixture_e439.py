"""Generated-only shape, padding, timing and raw-bit tests for E439."""

import argparse
from dataclasses import fields
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import benchmark_e439 as e439
import benchmark_e432 as e
from fixture_e432 import check_corner_gates, exact_oracle, verify_owner_abi

torch = e.torch
original = e.original


def timeline(case, device):
    stock_signatures, build_signatures, bmm_calls, sorts = [], [], [], []
    project_obs = stock_signatures
    matmul = torch.Tensor.__matmul__
    bmm = torch.bmm
    stable = original.stable_ranks

    def fingerprint(x):
        return (tuple(x.shape), tuple(x.stride()), str(x.dtype))

    def capture_matmul(a, b):
        project_obs.append((fingerprint(a), fingerprint(b)))
        return matmul(a, b)

    def capture_bmm(a, b):
        bmm_calls.append((fingerprint(a), fingerprint(b)))
        return bmm(a, b)

    def capture_stable(values, offsets):
        sorts.append((len(values), len(offsets)))
        return stable(values, offsets)

    resident = e439.Resident(case, device)
    with patch.object(torch.Tensor, "__matmul__", new=capture_matmul), patch.object(
        torch, "bmm", side_effect=capture_bmm
    ), patch.object(original, "stable_ranks", side_effect=capture_stable):
        reference = resident.score_and_rank("stock")
        count = e.case_geometry(case)["batches"]
        original_bmm = list(bmm_calls)
        assert len(bmm_calls) == count and len(sorts) == 1 and len(stock_signatures) == 2 * count
        project_obs = build_signatures
        store = resident.build()
        assert len(bmm_calls) == count and len(sorts) == 1
        assert len(build_signatures) == len(stock_signatures) and build_signatures == stock_signatures
        before_replay = len(build_signatures)
        a = resident.score_and_rank("cached", store)
        b = resident.score_and_rank("cached", store)
        assert len(build_signatures) == before_replay and len(sorts) == 3
        assert bmm_calls[count:] == original_bmm + original_bmm
    assert e.repeated(reference, a) and e.repeated(reference, b)
    assert e.repeated(reference, exact_oracle(case))
    assert {f.name for f in fields(store)} == {"owner", "padded"}
    assert {f.name for f in fields(store.padded[0])} == {"query", "keys"}
    expected_bytes = 0
    for rows, item in zip(e439.batches(case.corpus), store.padded, strict=True):
        local, valid = resident.panel.coordinates(rows)
        expected_q = case.corpus.qref[rows]
        assert np.array_equal(np.asarray([len(row) for row in local]), np.repeat(local.shape[1],len(rows)))
        index = np.arange(len(rows))
        assert np.array_equal(local[index, 0], case.corpus.offsets[rows])
        assert np.all(local[~valid] == np.broadcast_to(case.corpus.offsets[rows][:, None], local.shape)[~valid])
        assert all(v.device.type == device.type and v.dtype == torch.float32 for v in (item.keys, item.query))
        assert item.query.shape == (len(expected_q), e.RANK)
        assert item.keys.shape == (*local.shape, e.RANK)
        expected_bytes += (local.size + len(rows)) * e.RANK * 4
    assert store.padded[-1].query.shape[0] == case.corpus.scope.questions % e.BATCH != 0
    assert store.bytes == expected_bytes
    other = e439.Resident(case, device)
    try:
        other.scores_cached(store)
    except ValueError as exc:
        assert str(exc) == "e439-fixed-resident-cache-binding"
    else:
        raise AssertionError("cache accepted a different resident")
    return expected_bytes


def independent_one_ulp_gate():
    # A rank-perfect score drifting by a single raw ULP is a separate failure.
    old = np.array([1., 0., -.5, -2.], dtype=np.float32)
    almost = old.copy()
    almost[-1] = np.nextafter(almost[-1], np.float32(0.))
    ranks = np.arange(4, dtype=np.int32)
    report = e.parity((old,ranks),(almost,ranks),SimpleNamespace(offsets=np.array([0,4],np.int64)))
    assert report["exact_full_stable_ranks"] and report["exact_ordered_top3"]
    assert not report["raw_score_bits_exact"] and report["score_bit_mismatch_occurrences"] == 1


def test(device):
    e439.policy(device)
    out = {}
    small = e.generated_case("dyadic-fixture")
    shaped = timeline(small, device)
    if device.type == "cpu":
        verify_owner_abi(small)
    check_corner_gates()
    independent_one_ulp_gate()
    for tag in e.CASES:
        case = e.generated_case(tag)
        row = e439.run(case, device, 2, 2)
        shape = row["case_geometry"]
        bytes_exp = 64 * (shape["queries"] + shape["padded_key_occurrences"])
        assert row["logical_cached_projection_bytes"] == bytes_exp
        assert row["decision"]["qualified_as_bit_exact_full_ranking"]
        assert len(row["cold_matched_pairs"]) == len(row["warm_matched_pairs"]) == 4
        assert len(row["cold_order_and_scopes"]) == len(row["warm_order"]) == 8
        for lane in ("cold_order_and_scopes", "warm_order"):
            assert [r["lane"] for r in row[lane]] == [
                "stock", "cached", "cached", "stock", "cached", "stock", "stock", "cached"]
        assert all((r["build"] is None) == (r["lane"] == "stock") for r in row["cold_order_and_scopes"])
        assert all(r["allocator_cold_scope"] is None for r in row["cold_order_and_scopes"]) == (device.type == "cpu")
        out[tag] = {"canonical_case_sha256": case.case_sha256, "logical_cached_projection_bytes": bytes_exp,
                    "raw_score_bits_exact": True, "stable_full_ranking_exact": True}
    return {"study": "kam-e439-generated-occurrence-cache-v1", "device": device.type, "generated_only": True,
            "stock_projection_shapes_strides_dtypes_and_operation_order_reproduced": True,
            "cache_build_has_no_cosine_or_sort_and_both_replay_on_every_cached_request": True,
            "cache_contains_only_padded_projected_tensors": True, "short_tail_and_first_padded_key_indices_preserved": True,
            "original_dyadic_reference_logical_bytes": shaped, "fractional_dyadic_score_and_stable_rank_oracle": True,
            "same_rank_one_ulp_and_signed_zero_failures_detected": True, "independent_cold_warm_pairing": True,
            "native_numeric_inputs_opened": False, "profiles": out}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    flags = parser.parse_args()
    print(json.dumps(test(torch.device(flags.device)), ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                     allow_nan=False))
