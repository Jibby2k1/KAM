"""Exact rational replays of direct-logit and shared-feature margin identities."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
import json


def direct_cases():
    result = Counter()
    for n in range(2, 6):
        pool = tuple(range(n))
        for arity in range(1, n):
            for gold_tuple in combinations(pool, arity):
                gold = set(gold_tuple)
                for mass in product((1, 2, 4, 8), repeat=n):
                    total = sum(mass)
                    # A perturbation of coordinate i has exponential-mass derivative mass[i].
                    # Its derivative in the arithmetic mean of positives is either 1/g or 0.
                    target = [F(i in gold, arity) for i in pool]
                    gradient = [F(weight, total) - y for weight, y in zip(mass, target)]
                    for a in gold:
                        for b in sorted(set(pool) - gold):
                            if mass[a] < mass[b]:
                                continue
                            result["ordered_gold_other_pairs"] += 1
                            pa_minus_pb = F(mass[a] - mass[b], total)
                            pair_gap = F(mass[a] - mass[b], mass[a] + mass[b])
                            # log(r) >= 2(r−1)/(r+1) for r >= 1 by its positive atanh series.
                            # This rational lower bound avoids approximating the log-margin.
                            log_margin_lower = 2 * pair_gap
                            assert 0 <= pa_minus_pb <= pair_gap
                            for step in (F(1, 8), F(1), F(2)):
                                change = (-step * gradient[a]) - (-step * gradient[b])
                                assert change == step * (F(1, arity) - pa_minus_pb)
                                assert log_margin_lower + change > 0
                                result["exact_no_flip_step_checks"] += 1
                                if mass[a] == mass[b]:
                                    assert change == step / arity
                                    result["exact_tie_separation_checks"] += 1
                                if arity == 1:
                                    assert change > 0
                                    result["singleton_margin_increase_checks"] += 1
                                if mass[a] > mass[b] and change < 0:
                                    assert arity >= 2 and pa_minus_pb > F(1, arity)
                                    result["positive_margin_shrink_checks"] += 1
    assert all(result[k] > 0 for k in result)
    return result


def inner(al, bl):
    return sum(a * b for a, b in zip(al, bl))


def shared_cases():
    checked = Counter()
    # A fixed positive logistic-prefactor magnitude is an arbitrary scalar for the algebra.
    coords = tuple(product((-2, -1, 0, 1, 2), repeat=2))
    for start, train, held, scale in product(coords, coords, coords, (F(1, 8), F(1, 2), F(2))):
        new = tuple(a + scale * b for a, b in zip(start, train))
        change = inner(new, held) - inner(start, held)
        alignment = inner(train, held)
        assert change == scale * alignment
        assert (change > 0) == (alignment > 0)
        checked["positive" if change > 0 else "negative" if change < 0 else "zero"] += 1
    return checked


def examples():
    # Score vector (log 8, log 1, log 1), with first and second gold.
    others = (8, 1, 1)
    probabilities = [F(x, sum(others)) for x in others]
    gap_change = F(1, 2) + probabilities[2] - probabilities[0]
    positive_lower = 2 * F(others[0] - others[2], others[0] + others[2])
    assert positive_lower > 0 and gap_change == -F(1, 5)
    # The training contrast is exactly tied, so the logistic derivative coefficient is 1/2.
    start, train, held = (F(0), F(1, 5)), (1, 0), (-1, 1)
    train_margin = inner(start, train)
    assert train_margin == 0
    coefficient = F(1, 1 + 1)
    final = tuple(a + coefficient * b for a, b in zip(start, train))
    training = (inner(start, train), inner(final, train))
    heldout = (inner(start, held), inner(final, held))
    assert training == (F(0), F(1, 2)) and heldout == (F(1, 5), -F(3, 10))
    return {
        "two_gold_direct": {"initial_log_margin": "ln(8)", "change_per_unit_step": str(gap_change),
                            "probabilities": list(map(str, probabilities))},
        "shared_logistic_unit_step": {"initial_training_and_final": list(map(str, training)),
                                      "initial_held_and_final": list(map(str, heldout)),
                                      "exact_cross_contrast_inner_product": inner(train, held)},
    }


if __name__ == "__main__":
    print(json.dumps({"study": "kam-mean-positive-margin-lean-v1", "generated_only": True,
                      "direct_exact_checks": direct_cases(), "shared_exact_checks": shared_cases(),
                      "examples": examples()}, sort_keys=True, indent=2))
