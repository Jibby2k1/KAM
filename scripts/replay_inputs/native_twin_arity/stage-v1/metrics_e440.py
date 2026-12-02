"""Exact constituent and matched-arity diagnostics for measured evidence twins."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from math import comb

import numpy as np

METRICS = ('strict_twin', 'mean_directed_pair_correct', 'first_direction_strict',
           'second_direction_strict', 'mean_directed_pair_tied')


@dataclass(frozen=True)
class Twin:
    first: int
    second: int
    first_support: tuple
    second_support: tuple
    main_cluster: str
    document_cluster: str

    @property
    def exclusive(self):
        a, b = map(set, (self.first_support, self.second_support))
        x, y = sorted(a - b), sorted(b - a)
        if not x or not y:
            raise ValueError('Nonexclusive twin')
        return x, y

    @property
    def shape(self):
        return tuple(sorted(map(len, self.exclusive)))


def arithmetic(scores, offsets, twins):
    result = np.empty((len(scores), len(twins), len(METRICS)), dtype=np.float64)
    for ix, twin in enumerate(twins):
        a, b = twin.exclusive
        x = scores[:, offsets[twin.first]:offsets[twin.first + 1]]
        y = scores[:, offsets[twin.second]:offsets[twin.second + 1]]
        if x.shape != y.shape or min(a + b) < 0 or max(a + b) >= x.shape[1]:
            raise ValueError('Nonmatching candidate inventory')
        left_a, left_b = x[:, a], x[:, b]
        right_a, right_b = y[:, b], y[:, a]
        first, second = left_a[:, :, None] > left_b[:, None, :], right_a[:, :, None] > right_b[:, None, :]
        tie_first = left_a[:, :, None] == left_b[:, None, :]
        tie_second = right_a[:, :, None] == right_b[:, None, :]
        sf, ss = first.all(axis=(1, 2)), second.all(axis=(1, 2))
        if not np.array_equal(sf, left_a.min(axis=1) > left_b.max(axis=1)) or not np.array_equal(
                ss, right_a.min(axis=1) > right_b.max(axis=1)):
            raise ValueError('Contrast cutoff identity mismatch')
        result[:, ix] = np.stack((sf & ss, (first.mean(axis=(1, 2)) + second.mean(axis=(1, 2))) / 2,
                                  sf, ss, (tie_first.mean(axis=(1, 2)) + tie_second.mean(axis=(1, 2))) / 2), axis=1)
    return result


def random_floor(counts):
    exact = sum((Fraction(n, comb(p + q, p) ** 2) for (p, q), n in counts.items()), Fraction(0)) / sum(counts.values())
    return {'exact_fraction': str(exact), 'percent': float(100 * exact)}


def shape_census(twins):
    return Counter(row.shape for row in twins)


def common_weights(a, b, floor=5):
    first, second = shape_census(a), shape_census(b)
    return {shape: min(first[shape], second[shape]) for shape in sorted(first.keys() & second.keys())
            if first[shape] >= floor and second[shape] >= floor}


def bootstrap(delta, twins, weights, rng, draws=20_000, cluster_name='main_cluster'):
    if delta.shape != (5, len(twins), len(METRICS)):
        raise ValueError('Five matched fit seeds and original twins required')
    groups = {name: i for i, name in enumerate(sorted({getattr(row, cluster_name) for row in twins}))}
    cluster_draws = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=draws)
    seed_draws = rng.multinomial(5, np.full(5, 1 / 5), size=draws) / 5
    point = np.zeros(len(METRICS))
    mixture = np.zeros((draws, len(METRICS)))
    live = np.ones(draws, dtype=bool)
    total = sum(weights.values())
    score_shape = (delta.shape[0], delta.shape[2])
    for shape, weight in weights.items():
        ids = [i for i, row in enumerate(twins) if shape is None or row.shape == shape]
        by_group = np.zeros((len(groups), *score_shape))
        n_by_group = np.zeros(len(groups), dtype=np.int64)
        for i in ids:
            k = groups[getattr(twins[i], cluster_name)]
            by_group[k] += delta[:, i]
            n_by_group[k] += 1
        denom = cluster_draws @ n_by_group
        live &= denom > 0
        samples = (cluster_draws @ by_group.reshape(len(groups), -1)).reshape(draws, *score_shape)
        means = (samples * seed_draws[:, :, None]).sum(axis=1) / np.maximum(1, denom)[:, None]
        mixture += means * weight / total
        point += delta[:, ids].mean(axis=(0, 1)) * weight / total
    return point, mixture, live, len(groups)


def statistic(point, samples, live):
    n = int(live.sum())
    out = {'retained_draws': n, 'requested_draws': len(live), 'interval_withheld': n < .95 * len(live), 'metrics': {}}
    for i, name in enumerate(METRICS):
        pair = np.quantile(samples[live, i] * 100, (.025, .975)).tolist() if not out['interval_withheld'] else None
        out['metrics'][name] = {'point_pp': float(100 * point[i]), 'crossed_paired95_pp': pair}
    return out


def summarize(twins, raw):
    census = shape_census(twins)
    return {'twins': len(twins), 'document_components': len({row.document_cluster for row in twins}),
            'main_clusters': len({row.main_cluster for row in twins}), 'uniform_independent_strict_chance': random_floor(census),
            'shape_counts_at_least_five': {f'{p}x{q}': n for (p, q), n in sorted(census.items()) if n >= 5},
            'all_smaller_shape_count_total': sum(n for n in census.values() if n < 5),
            'scores': {name: {metric: float(value) for metric, value in zip(METRICS, data.mean(axis=(0, 1)), strict=True)}
                       for name, data in raw.items()}}
