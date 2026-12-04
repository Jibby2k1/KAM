"""Deterministic generated checks for nomination, dose matching, and held replay."""

from hashlib import sha256
from itertools import product
import json

import numpy as np

from select_head_masks import FIT_IDS, describe_pair_geometry, evaluate_recipient, match_controls, select_masks


def profile(first=0, second=4):
    energy = np.zeros((4, 32))
    energy[:, first] = 5
    energy[:, first ^ 1] = 4  # More energetic than the second group, but in the first group.
    energy[:, second] = 3
    energy[:, second ^ 1] = 3  # An exact tie, resolved by the smaller head index.
    pre = np.repeat((2 * np.ones((32, 32)) - np.eye(32))[None, :, :], 4, axis=0)
    post = pre / 2
    return {"projected_energy": energy, "source_mass": np.full((4, 32), .125), "pre_norm": pre, "post_norm": post}


def throws(function):
    try:
        function()
    except ValueError:
        return
    raise AssertionError("expected mask/geometry admission failure")


def independent_hash(mask):
    return sha256(b"kam-wikisql-head-sibling-v1\0" + json.dumps(mask, separators=(",", ":")).encode()).hexdigest()


def independent_rank(geometry):
    """Scalar reference using a separate 8-slot Cartesian enumeration."""
    valid = []
    for eight in product((1, 2, 3), (5, 6, 7), (1, 2, 3), (5, 6, 7), (1, 2, 3), (5, 6, 7), (1, 2, 3), (5, 6, 7)):
        mask = tuple(zip(eight[::2], eight[1::2], strict=True))
        mass = sum(geometry["source_mass"][l, h] for l, pair in enumerate(mask) for h in pair) / 8
        pre = sum(geometry["pre_norm"][l, x, y] for l, (x, y) in enumerate(mask)) / 4
        post = sum(geometry["post_norm"][l, x, y] for l, (x, y) in enumerate(mask)) / 4
        if abs(mass - .125) <= .05 and 1.6 <= pre <= 2.5 and .8 <= post <= 1.25:
            valid.append((independent_hash(mask), mask))
    return sorted(valid)


def check_scalar_census():
    geometry = profile()
    geometry["source_mass"][0, 1] = .875
    geometry["pre_norm"][1, 1, 5] = geometry["pre_norm"][1, 5, 1] = 10
    geometry["post_norm"][2, 2, 6] = geometry["post_norm"][2, 6, 2] = .125
    candidate = ((0, 4),) * 4
    report = match_controls(geometry, candidate)
    reference = independent_rank(geometry)
    assert report["passed"] and report["census"]["enumerated"] == 6561
    assert 2 < len(reference) < 6561 and report["census"]["pass_all"] == len(reference)
    controls = [x["geometry"]["mask"] for x in report["controls"]]
    assert [x["geometry"]["mask_sha256"] for x in report["controls"]] == [key for key, mask in reference[:2]]
    assert evaluate_recipient(geometry, candidate, controls)["passed"]
    # Held checking must fail with these same masks when the recipient doses change.
    held = profile()
    for layer, (a, b) in enumerate(controls[0]):
        held["post_norm"][layer, a, b] = held["post_norm"][layer, b, a] = 4
    held_gate = evaluate_recipient(held, candidate, controls)
    assert not held_gate["passed"] and not held_gate["controls"][0]["balance"]["post_norm_pass"]
    throws(lambda: evaluate_recipient(held, candidate, [controls[0], controls[0]]))
    throws(lambda: evaluate_recipient(held, candidate, [controls[0], [[0, 5]] * 4]))


def check_boundary_and_insufficient():
    candidate = ((0, 4),) * 4
    geometry = profile()
    geometry["source_mass"][:, :] = .55
    geometry["source_mass"][:, (0, 4)] = .5
    geometry["pre_norm"][:, :, :] = 1.6
    geometry["pre_norm"][:, 0, 4] = geometry["pre_norm"][:, 4, 0] = 2
    geometry["post_norm"][:, :, :] = 1.25
    geometry["post_norm"][:, 0, 4] = geometry["post_norm"][:, 4, 0] = 1
    boundary = match_controls(geometry, candidate)
    assert boundary["passed"] and boundary["census"]["pass_all"] == 6561
    geometry["post_norm"][:, :, :] = 10
    geometry["post_norm"][:, 0, 4] = geometry["post_norm"][:, 4, 0] = 1
    geometry["post_norm"][:, 1, 5] = geometry["post_norm"][:, 5, 1] = 1
    insufficient = match_controls(geometry, candidate)
    assert insufficient["census"]["pass_all"] == 1 and insufficient["controls"] == []
    assert not insufficient["passed"] and insufficient["status"] == "fewer_than_two_controls"
    geometry["post_norm"][:, 0, 4] = geometry["post_norm"][:, 4, 0] = 0
    assert match_controls(geometry, candidate)["status"] == "zero_candidate_dose"
    geometry["post_norm"][0, 0, 4] = 1
    throws(lambda: match_controls(geometry, candidate))
    throws(lambda: match_controls(profile(), [(1, 2)] * 4))


def check_own_and_transfer():
    fits = {FIT_IDS[0]: profile(), FIT_IDS[1]: profile(1, 8), FIT_IDS[2]: profile(12, 20)}
    report = select_masks(fits)
    candidates = report["candidate_masks"]
    assert candidates[str(FIT_IDS[0])]["mask"] == [[0, 4]] * 4
    assert candidates[str(FIT_IDS[1])]["mask"] == [[1, 8]] * 4
    assert candidates[str(FIT_IDS[2])]["mask"] == [[12, 20]] * 4
    overlap = report["pairwise_candidate_overlap"][f"{FIT_IDS[0]}:{FIT_IDS[1]}"]
    assert overlap["shared_query_head_locations"] == 0 and overlap["shared_kv_groups_in_blocks_9_to_12"] == [1] * 4
    comparisons = report["comparisons_by_recipient_then_donor"]
    assert sum(map(len, comparisons.values())) == 9 and report["all_own_and_ordered_transfer_matches_passed"]
    assert select_masks(dict(reversed(list(fits.items()))))["selection_sha256"] == report["selection_sha256"]
    # Recipient 1 produces a zero projected dose for recipient 2's nominated geometry only.
    fits[FIT_IDS[0]]["post_norm"][:, 1, 8] = fits[FIT_IDS[0]]["post_norm"][:, 8, 1] = 0
    failed = select_masks(fits)
    comparisons = failed["comparisons_by_recipient_then_donor"]
    assert not failed["all_own_and_ordered_transfer_matches_passed"]
    assert comparisons[str(FIT_IDS[0])][str(FIT_IDS[1])]["status"] == "zero_candidate_dose"
    assert comparisons[str(FIT_IDS[1])][str(FIT_IDS[0])]["passed"]


def check_pair_cancellation():
    values = np.zeros((4, 32))
    values[:, (0, 4, 8)] = [4., -4., 3.]
    post = np.abs(values[:, :, None] + values[:, None, :])
    heads = np.arange(32)
    post[:, heads, heads] = np.abs(values)
    first = {**profile(), "projected_energy": values**2, "post_norm": post}
    profiles = {seed: first for seed in FIT_IDS}
    selection = select_masks(profiles)
    diagnostic = describe_pair_geometry(profiles, selection)
    assert diagnostic["candidate_pairs_per_block"] == 448
    block = diagnostic["by_fit"][str(FIT_IDS[0])][0]
    nominated, best = block["nominated"], block["largest_combined_norm"]
    assert nominated["pair"] == [0, 4] and nominated["sum_head_projected_energy"] == 32
    assert nominated["mean_projected_pair_norm"] == 0 and nominated["fraction_of_max_combined_norm"] == 0
    assert nominated["normalized_triangle_deficit"] == 1 and nominated["mean_inner_product_lower_bound"] == -16
    assert best["pair"] == [0, 8] and best["sum_head_projected_energy"] == 25
    assert best["mean_projected_pair_norm"] == 7 and best["descending_combined_norm_rank"] == 1
    assert best["normalized_triangle_deficit"] == 0 and best["mean_inner_product_lower_bound"] == 12
    post[0, 0, 4] = post[0, 4, 0] = 9
    throws(lambda: describe_pair_geometry(profiles, selection))


if __name__ == "__main__":
    check_scalar_census()
    check_boundary_and_insufficient()
    check_own_and_transfer()
    check_pair_cancellation()
    print("Generated rank, exact sibling, recipient balance, held replay and projected-pair geometry checks passed.")
