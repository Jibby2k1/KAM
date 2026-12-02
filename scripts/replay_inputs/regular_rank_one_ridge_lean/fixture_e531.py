"""Replay the exact energy decomposition on generated signed graphs."""

from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json


def verify(edges, u, v, labels, rho):
    size = len(edges)
    degree = Counter((side, edge[side]) for edge in edges for side in range(2))
    assert set(degree.values()) == {2} and len(degree) == len(u) + len(v)
    total_factor_sq = sum(a * a for a in (*u, *v))
    ridge = rho * 2 / size
    baseline = rho - rho * rho / 2
    raw = sum((u[i] * v[j] - y) ** 2 for (i, j), y in zip(edges, labels)) / (2 * size)
    original = raw + ridge * total_factor_sq / 2
    shifted = sum((u[i] * v[j] - (1 - rho) * y) ** 2 + rho * (u[i] - y * v[j]) ** 2
                  for (i, j), y in zip(edges, labels)) / (2 * size)
    assert original == baseline + shifted
    bad = sum(y * u[i] * v[j] <= 0 for (i, j), y in zip(edges, labels))
    assert shifted >= bad * (1 - rho) ** 2 / (2 * size)
    return original


def run():
    cycle = tuple(sorted({(i, i) for i in range(3)} | {(i, (i + 1) % 3) for i in range(3)}))
    cases = 0
    grid = (Q(-2, 3), Q(1, 5), Q(1, 1), Q(3, 2))
    for latent in product(grid, repeat=6):
        labels = tuple(-1 if i == 0 else 1 for i, _j in cycle)
        verify(cycle, latent[:3], latent[3:], labels, Q(1, 128))
        cases += 1
    magnitude, rho = Q(3, 4), Q(7, 16)
    for left, right in product(product((-1, 1), repeat=3), repeat=2):
        labels = tuple(left[i] * right[j] for i, j in cycle)
        assert verify(cycle, tuple(magnitude * a for a in left), tuple(magnitude * b for b in right), labels, rho) == rho - rho * rho / 2
    benchmark_rho = Q(1, 128)
    benchmark_floor = benchmark_rho - benchmark_rho ** 2 / 2
    assert benchmark_floor == Q(255, 32768)
    return {'generated_exact_regular_states': cases, 'exact_gauged_attainments': 64,
            'e524_exact_global_objective': str(benchmark_floor), 'no_native_source': True}


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True))
