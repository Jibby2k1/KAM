"""Evaluate independent interventions on the two exact fields of a paired score."""

from collections import Counter
from itertools import product

import numpy as np


METRICS = ('strict_exclusive', 'macro_complete5', 'both_complete5', 'joint5')
CELLS = ('ordinary', 'center_only', 'direction_only', 'both')
EFFECTS = ('center', 'direction', 'interaction', 'full')
CONTRAST = np.array(((-.5, .5, -.5, .5), (-.5, -.5, .5, .5), (1, -1, -1, 1), (-1, 0, 0, 1)))


def reply(condition, code):
    if not condition:
        raise ValueError(f'e491-{code}')


def exact_fields(score_vectors):
    ratios = [[float(value).as_integer_ratio() for value in row] for row in score_vectors]
    scale = max(den for row in ratios for _, den in row)
    first, second, new_first, new_second = (
        [num * (scale // den) for num, den in row] for row in ratios
    )
    center = tuple(tuple(a + b for a, b in zip(left, right, strict=True))
                   for left, right in ((first, second), (new_first, new_second)))
    direction = tuple(tuple(a - b for a, b in zip(left, right, strict=True))
                      for left, right in ((first, second), (new_first, new_second)))
    return center, direction


def stable_order(values):
    return sorted(range(len(values)), key=lambda position: (-values[position], position))


def trial(vectors, support):
    centers, directions = exact_fields(vectors)
    left, right = support
    comparisons = tuple(product(sorted(left - right), sorted(right - left)))
    reply(bool(comparisons), 'no-exclusive-comparisons')
    gaps = [min(field[x] - field[y] for x, y in comparisons) for field in directions]
    signs = tuple(int(gap > 0) - int(gap < 0) for gap in gaps)
    metrics = []
    orders = []
    for d, c in product(directions, centers):
        forward = [x + y for x, y in zip(c, d, strict=True)]
        backward = [x - y for x, y in zip(c, d, strict=True)]
        strict = min(d[x] - d[y] - abs(c[x] - c[y]) for x, y in comparisons) > 0
        direct = all(forward[x] > forward[y] and backward[y] > backward[x] for x, y in comparisons)
        reply(strict == direct, 'exact-margin-identity')
        a, b = stable_order(forward), stable_order(backward)
        complete_a, complete_b = left <= set(a[:5]), right <= set(b[:5])
        both = complete_a and complete_b
        metrics.append((strict, (int(complete_a) + int(complete_b)) / 2, both, strict and both))
        orders.append((a, b))
    reply(all(not metrics[i][0] or signs[i // 2] > 0 for i in range(4)), 'nonpositive-direction-ranked-strictly')
    return np.asarray(metrics), orders, signs


def panel(values, ranks, paired, seed_count):
    components = len(paired.pairs)
    output = np.zeros((2, 4, 4, seed_count, components))
    direction_sign = np.zeros((2, 2, seed_count, components), dtype=np.int8)
    for component, (left, right) in enumerate(paired.pairs):
        offsets = paired.offsets
        first = slice(offsets[left], offsets[left + 1])
        second = slice(offsets[right], offsets[right + 1])
        supports = paired.support[left], paired.support[right]
        for seed in range(seed_count):
            original = values[seed, first], values[seed, second]
            for arm in range(2):
                cursor = (arm + 1) * seed_count + seed
                scores = (*original, values[cursor, first], values[cursor, second])
                metrics, order, signs = trial(scores, supports)
                for index, row in ((0, seed), (3, cursor)):
                    reply(order[index][0] == ranks[row, first].tolist()
                          and order[index][1] == ranks[row, second].tolist(), 'original-stable-rank-parity')
                output[arm, :, :, seed, component] = metrics
                direction_sign[arm, :, seed, component] = signs
    reply(np.array_equal(output[0, 0], output[1, 0]), 'shared-original-cells-differ')
    return output, direction_sign


def intervals(effects, draws, seed):
    seeds, components = effects.shape[-2:]
    rng = np.random.Generator(np.random.PCG64(seed))
    groups = rng.multinomial(components, np.full(components, 1 / components), size=draws) / components
    fits = rng.multinomial(seeds, np.full(seeds, 1 / seeds), size=draws) / seeds
    group_means = (groups @ effects.reshape(-1, components).T).reshape(draws, *effects.shape[:-1])
    crossed = np.einsum('...s,...s->...', group_means, fits[:, None, None, None, :])
    return np.quantile(crossed, [.025, .975], axis=0)


def summarize(output, signs, mask, draws=20_000, seed=491091):
    if not mask.any():
        return {'components': 0, 'arms': None}
    cells = output[..., mask]
    direction = signs[..., mask]
    effects = np.einsum('ec,acmsn->aemsn', CONTRAST, cells)
    reply(np.array_equal(effects[:, 0] + effects[:, 1], effects[:, 3]), 'exact-effect-sum')
    ci = intervals(effects, draws, seed)
    arms = {}
    for idx, arm in enumerate(('balanced', 'swap')):
        strict = cells[idx, :, 0].astype(bool)
        patterns = Counter(''.join(str(int(x)) for x in col) for col in strict.reshape(4, -1).T)
        arms[arm] = {
            'cell_means': {name: dict(zip(METRICS, (100 * cells[idx, c].mean((-1, -2))).tolist(), strict=True))
                           for c, name in enumerate(CELLS)},
            'cell_per_seed': {name: dict(zip(METRICS, (100 * cells[idx, c].mean(-1)).tolist(), strict=True))
                              for c, name in enumerate(CELLS)},
            'effects_points': {name: {metric: {'point': 100 * float(effects[idx, e, m].mean()),
                                               'paired_95': (100 * ci[:, idx, e, m]).tolist()}
                                      for m, metric in enumerate(METRICS)} for e, name in enumerate(EFFECTS)},
            'strict_patterns_cell_order': dict(sorted(patterns.items())),
            'strict_vs_ordinary': {name: {'gained': int((~strict[0] & strict[c]).sum()),
                                          'lost': int((strict[0] & ~strict[c]).sum())}
                                   for c, name in enumerate(CELLS) if c},
            'direction_sign_transitions': {f'{a}->{b}': int(((direction[idx, 0] == a) & (direction[idx, 1] == b)).sum())
                                           for a, b in product((-1, 0, 1), repeat=2)},
            'strict_acquired_with_nonpositive_ordinary_direction': {
                name: int((strict[c] & (direction[idx, 0] <= 0)).sum())
                for c, name in enumerate(CELLS) if c},
        }
    return {'components': int(mask.sum()), 'arms': arms}
