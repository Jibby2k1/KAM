"""Independent Fraction replay of finite information and minimax controls."""
from fractions import Fraction as Q
from itertools import product
import json
import random


def weighted_mean(rows, weights, dim):
    total = sum(weights)
    if not total:
        return (Q(0),) * dim
    return tuple(sum(w*x for w, x in zip(weights, column, strict=True)) / total for column in zip(*rows))


def by_observation(values, weights, observations, alphabet):
    result = {}
    for o in alphabet:
        selected = [i for i, obs in enumerate(observations) if obs == o]
        result[o] = weighted_mean([values[i] for i in selected], [weights[i] for i in selected], len(values[0]))
    return result


def distance2(a, b):
    return sum((x-y)**2 for x, y in zip(a, b, strict=True))


def loss(values, weights, predictions):
    return sum(w*distance2(v, z) for w, v, z in zip(weights, values, predictions, strict=True))


def apply(rule, observations):
    return [rule[o] for o in observations]


def exact_rosters():
    rng = random.Random(715013)
    for case in range(256):
        n = rng.randrange(2, 24)
        values = [tuple(Q(rng.randrange(-20,21), rng.randrange(1,20)) for _ in range(3)) for _ in range(n)]
        raw = [rng.randrange(0, 20) for _ in range(n)]
        if case == 0:
            weights = [Q(0)]*n
        else:
            raw[0] += 1
            weights = [Q(x,sum(raw)) for x in raw]
        fine = [rng.randrange(0, 5) for _ in range(n)]
        forget = {s: rng.randrange(0, 3) for s in range(6)}
        coarse = apply(forget, fine)
        m_f = by_observation(values, weights, fine, range(6))
        m_c = by_observation(values, weights, coarse, range(4))
        fine_predictions, coarse_predictions = apply(m_f, fine), apply(m_c, coarse)
        fine_loss = loss(values, weights, fine_predictions)
        coarse_loss = loss(values, weights, coarse_predictions)
        mean = weighted_mean(values, weights, 3)
        variance = loss(values, weights, [mean]*n)
        assert coarse_loss-fine_loss == loss(fine_predictions, weights, coarse_predictions)
        assert variance-coarse_loss == loss(coarse_predictions, weights, [mean]*n)
        assert (fine_loss < coarse_loss) == any(
            w > 0 and a != b for w, a, b in zip(weights, fine_predictions, coarse_predictions, strict=True)
        )
        guess = {o: tuple(Q(rng.randrange(-8,9),3) for _ in range(3)) for o in range(6)}
        guesses = apply(guess, fine)
        assert fine_loss + loss(fine_predictions, weights, guesses) == loss(values, weights, guesses)
        alt_guess = [tuple(-x for x in row) for row in guesses]
        assert fine_loss <= Q(1,7)*loss(values, weights, guesses) + Q(6,7)*loss(values, weights, alt_guess)
        assert (fine_loss == 0) == all(
            not (fine[i] == fine[j] and weights[i] and weights[j]) or values[i] == values[j]
            for i in range(n) for j in range(n)
        )
    return 256


def e705_rank_pair():
    odds = Q(4)
    probs = [x*odds/(1+x*odds) for x in [Q(1,2), Q(2)]]
    assert probs == [Q(2,3), Q(8,9)] and min(probs) > Q(1,2)
    values = [(x,) for x in probs]
    mean = weighted_mean(values, [Q(1,2)]*2, 1)
    assert mean == (Q(7,9),)
    risk = loss(values, [Q(1,2)]*2, [mean]*2)
    assert risk == Q(1,81) == max(distance2(v, mean) for v in values)
    other = [Q(3,4), Q(1,4)]
    other_mean = weighted_mean(values, other, 1)
    other_risk = loss(values, other, [other_mean]*2)
    assert other_mean == (Q(13,18),) and other_risk == Q(1,108)
    assert max(distance2(v, other_mean) for v in values) > risk
    return {
        "writes": [str(x) for x in probs], "balanced_bayes_mean": str(mean[0]),
        "balanced_bayes_and_pair_minimax_squared_risk": str(risk),
        "unequal_prior_mean": str(other_mean[0]), "unequal_prior_bayes_risk": str(other_risk),
    }


def e705_interval():
    # The observation inequalities are equivalent to e^offset in (1/4,4).
    f = lambda x: (4*x)/(4*x+1)
    lo, hi = f(Q(1,4)), f(Q(4))
    midpoint, cap = (hi+lo)/2, ((hi-lo)/2)**2
    assert (lo,hi,midpoint,cap) == (Q(1,2), Q(16,17), Q(49,68), Q(225,4624))
    previous = Q(0)
    for i in range(2,129):
        left = lo+(hi-lo)/i
        mirror = hi-(hi-lo)/i
        # Invert the held write to check these points come from admissible offsets.
        for w in [left, mirror]:
            x = w/(4*(1-w))
            assert Q(1,4) < x < 4 and f(x) == w
        score = (midpoint-left)**2
        assert score == (midpoint-mirror)**2 and previous <= score < cap
        previous = score
    return {
        "open_endpoints": [str(lo),str(hi)], "midpoint": str(midpoint),
        "squared_supremum": str(cap), "approach_pairs": 127,
    }


def e710_exact_score_roster():
    grid = tuple(Q(i,8) for i in [-7,-5,-3,-1,1,3,5,7])
    worlds = list(product(grid, repeat=2))
    weights = [Q(1,64)]*len(worlds)
    targets = [(x,) for x, _ in worlds]
    task = [x > 0 for x, _ in worlds]
    nuisance = [y > 0 for _, y in worlds]
    no_info = [None]*len(worlds)
    base = by_observation(targets, weights, no_info, [None])
    task_fit = by_observation(targets, weights, task, [False,True])
    nuisance_fit = by_observation(targets, weights, nuisance, [False,True])
    assert base[None] == nuisance_fit[False] == nuisance_fit[True] == (0,)
    assert task_fit == {False: (Q(-1,2),), True: (Q(1,2),)}
    base_loss = loss(targets, weights, apply(base, no_info))
    task_loss = loss(targets, weights, apply(task_fit, task))
    nuisance_loss = loss(targets, weights, apply(nuisance_fit, nuisance))
    assert (base_loss,task_loss,nuisance_loss) == (Q(21,64),Q(5,64),Q(21,64))
    assert base_loss-task_loss == loss(apply(task_fit, task), weights, apply(base, no_info)) == Q(1,4)
    return {"worlds": 64, "risk_without_task_sign": str(base_loss), "risk_with_task_sign": str(task_loss),
            "risk_with_nuisance_sign": str(nuisance_loss), "task_information_gain": "1/4"}


def report():
    return {
        "study": "kam-e715-observation-write-risk-v1",
        "exact_rational_vector_rosters": exact_rosters(),
        "fixed_winner_two_world": e705_rank_pair(),
        "fixed_winner_full_open_interval": e705_interval(),
        "e710_generated_score_roster": e710_exact_score_roster(),
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
