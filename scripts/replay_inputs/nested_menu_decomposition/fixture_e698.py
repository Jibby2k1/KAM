"""Independent Fraction replay of finite nested grid contrasts."""

from __future__ import annotations

from fractions import Fraction
from itertools import permutations, product
import json
from random import Random
from typing import Callable


Dose = int
Cube = Callable[[Dose, Dose, Dose], Fraction | int]
Grid = Callable[[Dose, Dose], Fraction | int]
LEVELS = (0, 1, 2)
POINT = {1: Fraction(1)}
ENDPOINT = {0: Fraction(1, 2), 2: Fraction(1, 2)}
POOL = {0: Fraction(1, 4), 1: Fraction(1, 2), 2: Fraction(1, 4)}


def integrate(g: Grid, lhs: dict, rhs: dict) -> Fraction:
    return sum(iw * jw * g(i, j) for (i, iw), (j, jw) in product(lhs.items(), rhs.items()))


def grid_components(g: Grid) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    center = integrate(g, POINT, POINT)
    endpoint = integrate(g, ENDPOINT, ENDPOINT)
    diagonal = sum(g(i, i) * weight for i, weight in ENDPOINT.items())
    outcomes = (center, integrate(g, ENDPOINT, POINT), integrate(g, POINT, ENDPOINT), endpoint)
    x = ((outcomes[1] - outcomes[0]) + (outcomes[3] - outcomes[2])) / 2
    y = ((outcomes[2] - outcomes[0]) + (outcomes[3] - outcomes[1])) / 2
    return diagonal - center, diagonal - endpoint, x, y


def nested(f: Cube) -> tuple[tuple[Fraction, ...], tuple[Fraction, ...], dict[int, tuple[Fraction, ...]]]:
    old = grid_components(lambda a, c: f(a, a, c))
    slices = {c: grid_components(lambda x, y: f(x, y, c)) for c in LEVELS}
    pooled = tuple(sum(w * slices[c][i] for c, w in POOL.items()) for i in range(4))
    assert old[2] == pooled[0]
    assert pooled[0] == sum(pooled[1:])
    assert old[0] == old[1] + sum(pooled[1:]) + old[3]
    assert pooled == grid_components(lambda x, y: sum(w * f(x, y, c) for c, w in POOL.items()))
    for i in range(4):
        low, mid, high = (slices[c][i] for c in LEVELS)
        even, odd = pooled[i] - mid, (high - low) / 2
        assert (low, mid, high) == (pooled[i] + even - odd, pooled[i] - even, pooled[i] + even + odd)
    return old, pooled, slices


def artificial_cube(k: tuple, x: tuple, y: tuple) -> Cube:
    return lambda a, b, c: k[c] * (a - 1) * (b - 1) + x[c] * abs(a - 1) + y[c] * abs(b - 1)


def offsets(k: tuple, transfer: tuple) -> Cube:
    return artificial_cube(k, tuple(-v / 2 + a for v, a in zip(k, transfer, strict=True)),
                           tuple(-v / 2 - a for v, a in zip(k, transfer, strict=True)))


def finite_draws(draws: int = 512) -> int:
    rng = Random(698017)
    for _ in range(draws):
        table = {abc: Fraction(rng.randrange(-128, 129), rng.randrange(1, 18))
                 for abc in product(LEVELS, repeat=3)}
        original = lambda a, b, c: table[a, b, c]
        old, pool, slices = nested(original)
        k, transfer = [[Fraction(rng.randrange(-17, 18), rng.randrange(1, 5)) for _ in LEVELS]
                       for _ in range(2)]
        delta = offsets(k, transfer)
        alternative = lambda a, b, c: original(a, b, c) + delta(a, b, c)
        other_old, other_pool, other_slices = nested(alternative)
        assert all(original(a, a, c) == alternative(a, a, c) for a, c in product(LEVELS, repeat=2))
        assert old == other_old and pool[0] == other_pool[0]
        for c in LEVELS:
            assert tuple(b - a for a, b in zip(slices[c], other_slices[c], strict=True)) == (
                0, k[c], -k[c]/2 + transfer[c], -k[c]/2 - transfer[c])
    return draws


def generated_examples() -> dict:
    sign_example = artificial_cube((-4, 2, -4), (3, 3, 3), (-1, -1, -1))
    old, pooled, slices = nested(sign_example)
    assert pooled == (1, -1, 3, -1) and slices[1] == (4, 2, 3, -1)

    zero = lambda a, b, c: 0
    perturbation = offsets((Fraction(6), Fraction(0), Fraction(2)), (0, 0, 0))
    assert all(perturbation(a, a, c) == zero(a, a, c) for a, c in product(LEVELS, repeat=2))
    assert all(perturbation(a, b, 1) == zero(a, b, 1) for a, b in product(LEVELS, repeat=2))
    _, hidden, _ = nested(perturbation)
    assert hidden == (0, 2, -1, -1)

    threeway = lambda a, b, c: abs((a - 1) * (b - 1) * (c - 1))
    old_ternary, grouped, _ = nested(threeway)
    ternary_game = {}
    for selector in product((False, True), repeat=3):
        laws = [ENDPOINT if flag else POINT for flag in selector]
        ternary_game[selector] = sum(aw * bw * cw * threeway(a,b,c)
                                    for (a,aw), (b,bw), (c,cw) in product(*(law.items() for law in laws)))
        assert ternary_game[selector] == int(all(selector))
    flat = [Fraction(0), Fraction(0), Fraction(0)]
    for order in permutations(range(3)):
        current = [False, False, False]
        for index in order:
            start = ternary_game[tuple(current)]
            current[index] = True
            flat[index] += (ternary_game[tuple(current)] - start) / 6
    assert [grouped[2], grouped[3], old_ternary[3]] == [Fraction(1,4), Fraction(1,4), Fraction(1,2)]
    assert flat == [Fraction(1,3), Fraction(1,3), Fraction(1,3)]

    return {
        "order": ["diagonal_gap", "code_endpoint_coupling", "x_centering", "y_centering"],
        "midpoint_and_pooled_signs": {"c_mid": list(map(str, slices[1])), "pooled": list(map(str, pooled)),
                                      "collapsed_a": str(old[2])},
        "same_collapsed_grid_and_complete_midpoint_slice": {"zero_pooled": ["0"] * 4,
                                                            "perturbed_pooled": list(map(str, hidden))},
        "grouped_and_flat_law_game": {"grouped_x_y_c": list(map(str, [grouped[2],grouped[3],old_ternary[3]])),
                                     "flat_x_y_c": list(map(str, flat))},
    }


if __name__ == "__main__":
    print(json.dumps({"study": "kam-e698-nested-menu-decomposition-v1",
                      "generated_cube_pairs": finite_draws(),
                      "examples": generated_examples()},
                     sort_keys=True, indent=2))
