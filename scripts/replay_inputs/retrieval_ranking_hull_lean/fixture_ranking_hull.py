"""Independent exact two-dimensional checks of the hull-margin certificate."""
from fractions import Fraction as F
from itertools import combinations, product
import json
from random import Random


def add(x, y):
    return tuple(a + b for a, b in zip(x, y))


def sub(x, y):
    return tuple(a - b for a, b in zip(x, y))


def scale(c, x):
    return tuple(c * a for a in x)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def cross(x, y):
    return x[0] * y[1] - x[1] * y[0]


def convex_witness(points, target):
    """Enumerate independent simplex faces and solve 2D barycentric equations."""
    if target in points:
        return ((target, F(1)),)
    for a, b in combinations(points, 2):
        direction = sub(b, a)
        delta = sub(target, a)
        if cross(delta, direction) == 0:
            t = F(dot(delta, direction), dot(direction, direction))
            if 0 <= t <= 1:
                return ((a, 1 - t), (b, t))
    for a, b, c in combinations(points, 3):
        u, v, delta = sub(b, a), sub(c, a), sub(target, a)
        determinant = cross(u, v)
        if determinant:
            s = F(cross(delta, v), determinant)
            t = F(cross(u, delta), determinant)
            if min(s, t, 1 - s - t) >= 0:
                return ((a, 1 - s - t), (b, s), (c, t))
    return None


def edge_projections(points):
    """Directly enumerate closest points on segments, including singleton faces."""
    yield from points
    for a, b in combinations(points, 2):
        d = sub(b, a)
        t = min(F(1), max(F(0), F(-dot(a, d), dot(d, d))))
        yield add(a, scale(t, d))


def validate(points, directions):
    origin = (0, 0)
    zero = convex_witness(points, origin)
    p = origin if zero else min(edge_projections(points), key=lambda x: dot(x, x))
    witness = convex_witness(points, p)
    assert witness and all(weight >= 0 and point in points for point, weight in witness)
    assert sum(weight for _, weight in witness) == 1
    assert tuple(sum(weight * point[i] for point, weight in witness) for i in range(2)) == p
    margin_sq = dot(p, p)
    assert bool(zero) == (margin_sq == 0)
    assert min(dot(p, x) for x in points) == margin_sq
    for w in directions:
        worst = min(dot(w, x) for x in points)
        assert worst <= dot(w, p)
        if worst > 0:
            assert worst * worst <= dot(w, w) * margin_sq
    return margin_sq


def main():
    grid = tuple(product(range(-1, 2), repeat=2))
    fixtures = [spec for n in range(1, 10) for spec in combinations(grid, n)]
    rng = Random(38941063)
    for _ in range(128):
        points = rng.sample(tuple(product(range(-4, 5), repeat=2)), rng.randrange(2, 11))
        fixtures.append(tuple(sorted(points)))
    zeros = sum(validate(points, grid) == 0 for points in fixtures)
    assert validate(((1, -2), (1, 2)), grid) == 1
    assert validate(((0, 1), (1, 0)), grid) == F(1, 2)
    assert validate(((0, 1), (0, -1)), grid) == 0
    assert validate(((F(1, 1000), -1), (F(1, 1000), 1)), grid) == F(1, 10**6)
    signs = (1, 1, 1, -1)
    tested = [tuple(x*y for x in (a, b) for y in (c, d))
              for a, b, c, d in product(range(-2, 3), repeat=4)]
    assert max(sum(x*y > 0 for x, y in zip(pattern, signs)) for pattern in tested) == 3
    assert tuple(dot(q, k) for q in ((1, 0), (0, 1)) for k in ((1, 1), (1, -1))) == signs
    assert [(1 - k, -(1 - k)**2) for k in (0, 1, 2)] == [(1, -1), (0, 0), (-1, -1)]
    print(json.dumps({
        "exact_feature_sets": len(fixtures), "zero_witness_sets": zeros,
        "positive_margin_sets": len(fixtures) - zeros, "exact_directions_per_set": len(grid),
        "extra_named_hulls": 4, "rank_one_small_integer_tables": len(tested),
        "largest_rank_one_strict_success_count": 3, "rank_two_strict_success_count": 4,
        "one_dimensional_radial_repair": True,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
