"""Generated exact search and source census tests for the BF16 lattice certificate."""

from copy import deepcopy
from fractions import Fraction
from itertools import product
import math

import numpy as np
import torch

from fixture_review_stock import invented_rows, invented_tape
import lattice_feasibility as census
from lattice_bound import certify, support_upper, word_steps


def exhaustive_words():
    all_bits = np.arange(65536, dtype=np.uint16)
    finite = (all_bits & 0x7f80) != 0x7f80
    stock = torch.from_numpy(all_bits[finite].view(np.int16).copy()).view(torch.bfloat16)
    plus, minus = word_steps(stock)  # Also cross-checks torch.nextafter word-for-word.
    # Independent strict-real convention including both signed zero encodings.
    numeric = stock.double().numpy()
    ordered = np.unique(numeric)
    successors = np.append(ordered, np.inf)[np.searchsorted(ordered, numeric, side="right")]
    predecessors = np.insert(ordered, 0, -np.inf)[np.searchsorted(ordered, numeric, side="left")]
    assert len(stock) == 65280
    np.testing.assert_array_equal(plus, successors - numeric)
    np.testing.assert_array_equal(minus, numeric - predecessors)
    left, right = word_steps(torch.tensor([1., -1., 0., -0.], dtype=torch.bfloat16))
    assert left[0] == right[1] == 2**-7 and right[0] == left[1] == 2**-8
    assert all(gap == 2**-133 for gap in (*left[-2:], *right[-2:]))


def exact_knapsack():
    generator = np.random.Generator(np.random.PCG64(188239))
    for _ in range(120):
        weights = generator.integers(0, 22, size=8).tolist()
        costs = [2**power for power in generator.integers(0, 7, size=8).tolist()]
        budget = int(generator.integers(0, 100))
        true_max = max(sum(w * bit for w, bit in zip(weights, mapping, strict=True)) for mapping in product((0, 1), repeat=8)
                       if sum(c * bit for c, bit in zip(costs, mapping, strict=True)) <= budget)
        options = [(w, c) for w, c in zip(weights, costs, strict=True) if w > 0 and c <= budget]
        remaining, fractional = budget, Fraction(0)
        for weight, cost in sorted(options, key=lambda item: Fraction(*item), reverse=True):
            fill = min(cost, remaining)
            fractional += Fraction(fill * weight, cost)
            remaining -= fill
        upper, count = support_upper(weights, costs, budget)
        assert Fraction(upper) >= fractional >= true_max and count == len(options)
        assert float(fractional) <= upper <= float(fractional) + 2.e-12
    assert support_upper([1, 2], [3, 4], 0.) == (0., 0)


def signs_and_exact_reachable():
    row = torch.tensor([1.], dtype=torch.bfloat16)
    spacings = word_steps(row)
    plus = certify([1.], spacings, .006)
    minus = certify([-1.], spacings, .006)
    assert plus.below_threshold and plus.affordable_coordinates == 0
    assert not minus.below_threshold and minus.affordable_coordinates == 1 and minus.upper_signed_alignment >= 1.
    assert certify([-1.], spacings, .001).below_threshold
    extrema = torch.tensor([torch.finfo(torch.bfloat16).max], dtype=torch.bfloat16)
    assert certify([1.], word_steps(extrema), 1.e37).below_threshold
    stock = torch.tensor([1., 1., -.5], dtype=torch.bfloat16)
    candidates = torch.tensor([float(x) for x in (.4921875, .494140625, .49609375, .498046875, .5,
        .50390625, .5078125, .51171875, .98828125, .9921875, .99609375, 1., 1.0078125, 1.015625)], dtype=torch.bfloat16).double().numpy()
    stock_double = stock.double().numpy()
    deltas = [np.asarray([x, y, -z]) - stock_double for x, y, z in product(candidates, repeat=3)]
    dose = .009
    usable = [delta for delta in deltas if 0. < np.linalg.norm(delta) <= 1.05 * dose]
    for raw in ([3., 1., 4.], [-3., 1., 4.], [0., 1., -1.], [1., -3., 2.]):
        direction = np.asarray(raw, dtype=np.float64)
        direction /= np.linalg.norm(direction)
        exact_discrete = max(float(np.dot(delta, direction)) / np.linalg.norm(delta) for delta in usable)
        proof = certify(direction, word_steps(stock), dose)
        assert math.isfinite(proof.upper_signed_alignment) and proof.upper_signed_alignment >= exact_discrete


def original_eligibility_replay():
    rows = invented_rows()
    for number in range(48, 52):
        fresh = {**rows[-1], "id": f"{number:064x}"}
        rows.append(fresh)
    tapes = {}
    total_failed = 0
    archived_fit = {}
    for fit, seed in enumerate(census.gate.SEEDS):
        tape = invented_tape(rows, physical_limit=len(rows))
        failed = 0
        for record in tape:
            ordinal = int(record["id"], 16)
            excluded = record["arm"] == "top4-linear" and ((record["age"] == 64 and ordinal < 17 and fit == 0)
                        or (record["age"] == 256 and ordinal < 13 and fit == 1))
            failed += int(excluded)
            updated = {}
            for role, payload in record["worlds"].items():
                x = payload["incoming"].clone()
                x[1:] = 1.
                up = payload["up"].clone()
                if excluded and role != "intact":
                    up[1:] *= 2**-14
                # The physical reader must not inspect any value of these fields.
                updated[role] = {**payload, "incoming": x, "up": up, "outgoing": x + up,
                                 "mean": object(), "first": object(), "summed": object()}
            record["worlds"] = updated
        tapes[seed] = tape
        archived_fit[str(seed)] = {"within_tangent_cap": 208 - failed}
        total_failed += failed
    assert total_failed == 30
    original = {"cell_precondition_categories": {census.EVALUATED: 594, "insufficient_tangent_cap": 30},
                "cell_eligible_by_fit": archived_fit, "article_funnel": {"within_tangent_cap": 35},
                "geometry": {"required_articles": 24, "required_each_band": 8}}
    aggregate = census.assess(rows, tapes, original)
    assert aggregate["registered_evaluated_cells"] == aggregate["cells_with_at_least_one_signed_impossibility"] == 594
    assert aggregate["certified_impossible_sign_count_per_cell"]["4"] == 594
    for key in ("original_cap_preserved", "original_cap_dropped_and_unexamined_cells_unresolved"):
        assert aggregate[key]["coverage_gate_certified_impossible"] and aggregate[key]["at_most_articles"] == 0
    assert all(item["cells_unresolved"] == 0 for item in aggregate["signed_roles"].values())
    wrong = deepcopy(original)
    wrong["cell_eligible_by_fit"][str(census.gate.SEEDS[0])]["within_tangent_cap"] += 1
    try:
        census.assess(rows, tapes, wrong)
    except ValueError as error:
        assert "did not reproduce" in str(error)
    else:
        raise AssertionError("wrong archived fit eligibility replay was accepted")


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    exhaustive_words()
    exact_knapsack()
    signs_and_exact_reachable()
    original_eligibility_replay()
    print("65,280 BF16 words, exhaustive binary and fractional bounds, signed cases, 52×12 generated roster verified")


if __name__ == "__main__":
    main()
