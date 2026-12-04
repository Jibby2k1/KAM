"""Verify the cross-fit reductions on invented, explicitly dense operators."""

import json
import math
from pathlib import Path
from unittest.mock import patch

import torch

import cross_fit_operator_geometry as audit


OUTPUT, INPUT = 13, 11
DTYPE = torch.float64
RANK_SIX = (9., 8., 6., 5., 4., 2.)


def factors(singular, output_basis=None, input_basis=None):
    n = len(singular)
    out = output_basis if output_basis is not None else torch.eye(OUTPUT, dtype=DTYPE)
    incoming = input_basis if input_basis is not None else torch.eye(INPUT, dtype=DTYPE)
    return out[:, :n] * torch.tensor(singular, dtype=DTYPE), incoming[:, :n].T


def sum_factors(first, second):
    return torch.cat((first[0], second[0]), 1), torch.cat((first[1], second[1]), 0)


def dense(pair):
    return pair[0] @ pair[1]


def rotate(width, first, second, angle):
    result = torch.eye(width, dtype=DTYPE)
    result[first, first] = result[second, second] = math.cos(angle)
    result[first, second], result[second, first] = -math.sin(angle), math.sin(angle)
    return result


def close(actual, expected):
    assert math.isclose(actual, float(expected), abs_tol=1e-12, rel_tol=1e-12), (actual, expected)


def dense_capture(plane_operator, target, axis):
    matrix = plane_operator if axis == "output" else plane_operator.T
    operand = target if axis == "output" else target.T
    left, _, _ = torch.linalg.svd(matrix, full_matrices=False)
    projection = left[:, :audit.TOP].T @ operand
    return (projection.square().sum() / operand.square().sum()).item()


def inspect_rotations():
    out_angle, in_angle = .55, -.73
    out_rotation = rotate(OUTPUT, 4, 8, out_angle)
    input_rotation = rotate(INPUT, 2, 9, in_angle)
    raw = factors(RANK_SIX)
    rotated = factors((7., 6., 5., 3., 2., 1.), out_rotation, input_rotation)
    first_parent = factors((11., 7., 6., 4., 3., 1.), rotate(OUTPUT, 0, 10, .6), rotate(INPUT, 4, 8, .38))
    second_parent = factors((8., 7., 4., 3., 2., 1.), rotate(OUTPUT, 1, 9, .8), rotate(INPUT, 1, 8, -.42))
    parents = first_parent, second_parent
    ends = sum_factors(first_parent, raw), sum_factors(second_parent, rotated)
    fits = tuple(audit.fit_operators(parent, endpoint) for parent, endpoint in zip(parents, ends, strict=True))
    measured = audit.compare(*fits)
    deltas = tuple(dense(endpoint) - dense(parent) for parent, endpoint in zip(parents, ends, strict=True))
    for fit, d in zip(fits, deltas, strict=True):
        close(fit.delta.frobenius, torch.linalg.vector_norm(d))
        assert fit.delta.rank == 6
    a, b = deltas
    close(measured["signed_frobenius_delta_cosine"], (a * b).sum() / (a.norm() * b.norm()))
    close(measured["recipient_delta_own_top_five_ceiling"], dense_capture(b, b, "output"))
    for axis, angle in (("output", out_angle), ("input", in_angle)):
        row = measured["axes"][axis]
        active = dense_capture(a, b, axis)
        baseline = dense_capture(dense(first_parent), b, axis)
        close(row["donor_delta_capture"], active)
        close(row["donor_parent_capture"], baseline)
        close(row["delta_minus_parent_capture"], active - baseline)
        assert row["delta_principal_angles"]["compared_dimensions"] == 5
        close(row["delta_principal_angles"]["mean_squared_overlap"], (4 + math.cos(angle)**2) / 5)

    negated = factors(tuple(-value for value in RANK_SIX))
    opposite = audit.fit_operators(first_parent, sum_factors(first_parent, negated))
    flipped = audit.compare(fits[0], opposite)
    close(flipped["signed_frobenius_delta_cosine"], -1.)
    for row in flipped["axes"].values():
        close(row["delta_principal_angles"]["mean_squared_overlap"], 1.)
        close(row["donor_delta_capture"], flipped["recipient_delta_own_top_five_ceiling"])
    return parents, ends


def inspect_ineligible():
    parent = factors(RANK_SIX)
    identical = audit.fit_operators(parent, parent)
    split_rotation = rotate(len(RANK_SIX), 0, 4, .59)
    equivalent = audit.fit_operators(parent, (parent[0] @ split_rotation, split_rotation.T @ parent[1]))
    tiny = audit.fit_operators(parent, (parent[0] * (1 + 1e-12), parent[1]))
    assert not any(fit.has_delta for fit in (identical, equivalent, tiny))

    five = factors((9., 8., 6., 5., 4.))
    four = factors((9., 8., 6., 5.))
    untied = audit.fit_operators(parent, sum_factors(parent, five))
    low_rank = audit.fit_operators(parent, sum_factors(parent, four))
    assert audit.fit_audit(untied)["delta_top_five"]["status"] == "full_top_five"
    close(audit.fit_audit(untied)["delta_top_five"]["relative_boundary_gap"], 4 / 9)
    assert audit.fit_audit(low_rank)["delta_top_five"]["status"] == "rank_below_five"
    assert audit.own_ceiling(low_rank) is None

    tie = factors((9., 8., 6., 5., 4., 4.))
    tied_parent = audit.fit_operators(tie, sum_factors(tie, five))
    tied_delta = audit.fit_operators(parent, sum_factors(parent, tie))
    assert audit.fit_audit(tied_parent)["parent_top_five"]["status"] == "tied_at_cutoff"
    assert audit.fit_audit(tied_delta)["delta_top_five"]["status"] == "tied_at_cutoff"
    assert audit.own_ceiling(tied_delta) is None

    mixed = audit.cross_seed_rows({1: untied, 2: tied_parent, 3: tied_delta})
    assert len(mixed) == 6
    counts = audit.summarize_pair_rows(mixed)
    assert counts["signed_frobenius_delta_cosine"]["defined"] == 6
    for axis in audit.AXES:
        results = counts["axes"][axis]
        assert results["donor_delta_capture"]["defined"] == 4
        assert results["donor_parent_capture"]["defined"] == 4
        assert results["primary_complete_pairs"]["defined_pairs"] == 2
        expected = results["primary_complete_pairs"]
        close(expected["mean_delta_minus_parent_capture"], expected["mean_delta_capture"] - expected["mean_parent_capture"])
    missing = audit.compare(untied, equivalent)
    assert missing["signed_frobenius_delta_cosine"] is None and missing["recipient_delta_own_top_five_ceiling"] is None
    assert missing["axes"]["input"]["donor_parent_capture"] is None


def inspect_receipt(parents, endpoints):
    def generated_pair(source, work, seed):
        assert source == Path("invented-parent") and work == Path("invented-endpoint")
        index = audit.geometry.SEEDS.index(seed) % len(parents)
        return tuple([pair] * len(audit.geometry.LAYERS) for pair in (parents[index], endpoints[index]))

    with patch.object(audit, "read_frozen_pair", generated_pair), patch.object(
        audit.geometry, "_layer_map", lambda state, slot, cpu: (None, None, state[slot])
    ):
        protocol = Path(__file__).with_name("CROSS_FIT_OPERATOR_PROSPECT.md")
        receipt = audit.run(Path("invented-parent"), Path("invented-endpoint"), protocol, audit.PROTOCOL_SHA256)
    text = json.dumps(receipt, allow_nan=False)
    assert "tensor(" not in text and "invented-parent" not in text
    assert "summary" not in receipt and len(receipt["layers"]) == 4
    assert [layer["layer"] for layer in receipt["layers"]] == list(audit.geometry.LAYERS)
    for layer in receipt["layers"]:
        assert len(layer["fits"]) == 3 and len(layer["ordered_pairs"]) == 6
        assert all(layer["summary"]["axes"][axis]["primary_complete_pairs"]["defined_pairs"] == 6 for axis in audit.AXES)


def main():
    torch.set_num_threads(1)
    inspect_receipt(*inspect_rotations())
    inspect_ineligible()
    print("Generated dense cross-fit geometry, rotation, sign, rank and receipt checks passed")


if __name__ == "__main__":
    main()
