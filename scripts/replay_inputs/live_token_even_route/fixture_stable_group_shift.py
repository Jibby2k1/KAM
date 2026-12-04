"""Generated checks of the strict group-score shift and its numerical scope."""

import math

import torch

from stable_group_shift import stable_group_shift


def logistic(value):
    return 1. / (1. + math.exp(-value))


def quantity(scores, support, group, offset):
    shifted = scores.double() + group.double() * offset
    return float(shifted[support].softmax(0)[group[support]].sum())


def lean_toy():
    score = torch.tensor([2., 1., 0.], dtype=torch.float32)
    support = torch.tensor([True, True, False])
    group = torch.tensor([True, False, True])
    above = stable_group_shift(score, support, group, logistic(3.), top_k=2)
    assert above.lower == -math.inf and above.upper == 1.
    assert above.status == "outside_upper"
    assert math.isclose(above.required_shift, 2., rel_tol=1e-14)
    assert math.isclose(quantity(score, support, group, above.required_shift), logistic(3.))
    assert set((score.double() + group.double() * above.required_shift).topk(2).indices.tolist()) == {0, 2}

    kept = stable_group_shift(score, support, group, .5, top_k=2)
    assert kept.required_shift == -1. and kept.status == "ideal_strict_feasible"
    same = stable_group_shift(score, support, group, logistic(1.), top_k=2)
    assert same.status == "already_same" and same.required_shift == 0.
    for within in (-4e-16, 0., 4e-16):
        uncertain = stable_group_shift(score, support, group, logistic(2. + within), top_k=2)
        assert uncertain.status == "boundary_uncertified" and uncertain.near_bounds == ("upper",)
    for wider, status in ((-1e-9, "ideal_strict_feasible"), (1e-9, "outside_upper")):
        separated = stable_group_shift(score, support, group, logistic(2. + wider), top_k=2)
        assert separated.status == status
    flipped = stable_group_shift(score, support, ~group, logistic(-3.), top_k=2)
    assert flipped.lower == -1. and flipped.upper == math.inf and flipped.status == "outside_lower"


def edge_rows():
    scores = torch.tensor([5., 4., 3., 2., 2., 0.], dtype=torch.float32)
    support = torch.tensor([True, True, True, True, False, False])
    group = torch.tensor([True, False, True, False, True, False])
    assert stable_group_shift(scores, support, group, .5).status == "stock_tied"
    scores[4] = 7.
    assert stable_group_shift(scores, support, group, .5).status == "stock_not_top_k"
    scores[4] = 1.
    for tags, fraction in ((support, 1.), (~support, 0.)):
        pure = stable_group_shift(scores, support, tags, .5)
        assert pure.status == "pure_support" and pure.stock_fraction == fraction and pure.required_shift is None

    # With all keys selected there are no cross-boundary pairs. A small ideal
    # shift can still disappear when added to the stored FP32 scores.
    large = torch.tensor([2.**24, 2.**24], dtype=torch.float32)
    both = torch.ones(2, dtype=torch.bool)
    first = torch.tensor([True, False])
    ideal = stable_group_shift(large, both, first, .51)
    assert ideal.status == "ideal_strict_feasible" and ideal.lower == -math.inf and ideal.upper == math.inf
    assert abs(ideal.log_odds_residual) < 1e-15
    assert torch.equal(large, large + first.float() * ideal.required_shift)

    # Even binary64 can lose the requested correction at extreme relative
    # score scales. The open route is unbounded, but the returned offset has
    # an explicit uncertified target residual.
    huge = torch.tensor([1e25, 0.], dtype=torch.float32)
    numeric = stable_group_shift(huge, both, first, .51)
    assert numeric.status == "offset_uncertified" and abs(numeric.log_odds_residual) > .03
    for invalid in (0., 1., -1., float("nan"), math.inf):
        try:
            stable_group_shift(scores, support, group, invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("an invalid target fraction was accepted")


def generated_pairs():
    generator = torch.Generator().manual_seed(881145)
    statuses = set()
    for iteration in range(256):
        width = 5 + iteration % 10
        scores = torch.randn(width, generator=generator, dtype=torch.float32) * 3.
        group = torch.rand(width, generator=generator) > .45
        support = torch.zeros(width, dtype=torch.bool).scatter_(0, scores.topk(4).indices, True)
        target = .0001 + .9998 * float(torch.rand((), generator=generator, dtype=torch.float64))
        result = stable_group_shift(scores, support, group, target)
        statuses.add(result.status)
        if result.status == "pure_support":
            continue
        assert result.required_shift is not None
        inside = support.nonzero().flatten().tolist()
        outside = (~support).nonzero().flatten().tolist()
        lower, upper = -math.inf, math.inf
        strict = True
        for i in inside:
            for j in outside:
                left, right = float(scores[i]), float(scores[j])
                if group[i] and not group[j]:
                    lower = max(lower, right - left)
                if not group[i] and group[j]:
                    upper = min(upper, left - right)
                left += result.required_shift if group[i] else 0.
                right += result.required_shift if group[j] else 0.
                strict &= left > right
        assert (result.lower, result.upper) == (lower, upper)
        assert strict == (result.status == "ideal_strict_feasible")
        assert math.isclose(quantity(scores, support, group, result.required_shift), target,
                            rel_tol=1e-12, abs_tol=2e-15)
    assert {"ideal_strict_feasible", "outside_lower", "outside_upper", "pure_support"} <= statuses


if __name__ == "__main__":
    torch.set_num_threads(1)
    lean_toy()
    edge_rows()
    generated_pairs()
    print("Lean toy, binary64 guards, FP32 limitations and 256 generated pairwise checks passed")
