from itertools import product

import numpy as np

from kam.data.markov_induction import posterior_predictive
from kam.data.markov_switching import count_predictive, draw, weighted_switch_predictive


def slow_likelihood(prefix, states, prior, switch):
    counts = np.zeros((states, states))
    mass = 1.
    for t, (a, b) in enumerate(zip(prefix[:-1], prefix[1:])):
        if t == switch:
            counts.fill(0.)
        row = counts[a] + prior
        mass *= row[b] / row.sum()
        counts[a, b] += 1
    if len(prefix) - 1 == switch:
        counts.fill(0.)
    row = counts[prefix[-1]] + prior
    return mass, row / row.sum()


def test_exact_candidate_mixture_for_every_binary_history():
    width, states, prior, switches, retention = 7, 2, .5, (1, 3, 5), .25
    prefixes = np.asarray(list(product(range(states), repeat=width)))
    observed, changed = weighted_switch_predictive(prefixes, states, prior, switches, retention)
    for i, prefix in enumerate(prefixes):
        for t in range(width):
            predictions = [slow_likelihood(prefix[:t + 1], states, prior, s) for s in (-1, *switches)]
            pi = [retention, *([(1 - retention) / len(switches)] * len(switches))]
            z = np.asarray([p * e[0] for p, e in zip(pi, predictions)])
            want = sum(w * e[1] for w, e in zip(z / z.sum(), predictions))
            np.testing.assert_allclose(observed[i, t], want, rtol=0., atol=4e-16)
            np.testing.assert_allclose(changed[i, t], sum(z[j + 1] for j, s in enumerate(switches) if s <= t) / z.sum(),
                                       rtol=0., atol=4e-16)


def test_predictions_are_causal_and_no_switch_counts_match():
    a = np.array([[0, 1, 0, 1, 1, 0], [0, 1, 0, 0, 0, 0]])
    p, _ = weighted_switch_predictive(a, 2, .5, (1, 3, 5))
    np.testing.assert_array_equal(p[0, :3], p[1, :3])
    np.testing.assert_array_equal(count_predictive(a, 2, .5, known_switch=np.full(len(a), -1)),
                                  posterior_predictive(a, np.full((2, 2), .5)))
    read = count_predictive(a, 2, .5, window=1)
    for k in range(1, a.shape[1]):
        np.testing.assert_array_equal(read[:, k], posterior_predictive(a[:, k - 1:k + 1], np.full((2, 2), .5))[:, -1])


def test_active_probabilities_follow_hidden_switch_but_do_not_enter_reader():
    episodes = draw(391, 24, 12, 2, .5, (3, 5, 7))
    assert len(set(episodes.identities())) == len(episodes.symbols)
    probabilities = episodes.active_probabilities()
    assert probabilities.shape == (24, 12, 2)
    for row, change in enumerate(episodes.switch_step):
        for step, state in enumerate(episodes.symbols[row, :-1]):
            regime = int(0 <= change <= step)
            np.testing.assert_array_equal(probabilities[row, step], episodes.matrices[row, regime, state])
