"""Exact generated attention states and nonlinear continuations, using only Fraction."""

from argparse import ArgumentParser
from fractions import Fraction as Q
import json
from random import Random


def add(x, y):
    return tuple(a + b for a, b in zip(x, y, strict=True))


def sub(x, y):
    return tuple(a - b for a, b in zip(x, y, strict=True))


def attention(weights, values):
    return tuple(sum(w * x for w, x in zip(weights, feature, strict=True))
                 for feature in zip(*values, strict=True))


def contrast(y00, y10, y01, y11):
    return (y11 - y10) - (y01 - y00)


def norm_sq(x):
    return sum(v * v for v in x)


def generated():
    rng = Random(500193)
    for _ in range(4096):
        slots = rng.randrange(2, 7)
        left, right = ([rng.randrange(1, 10) for _ in range(slots)] for _ in range(2))
        p = tuple(Q(n, sum(left)) for n in left)
        q = tuple(Q(n, sum(right)) for n in right)
        original = [tuple(Q(rng.randrange(-8, 9), 4) for _ in range(3)) for _ in range(slots)]
        changed = original.copy()
        i = rng.randrange(slots)
        changed[i] = add(original[i], tuple(Q(rng.randrange(-9, 10), 5) for _ in range(3)))
        cells = [attention(w, state) for state, w in
                 ((original, p), (original, q), (changed, p), (changed, q))]
        x00, x10, x01, x11 = cells
        a, b = sub(x10, x00), sub(x01, x00)
        shadow = add(add(x00, a), b)
        c = sub(x11, shadow)
        assert c == tuple((q[i] - p[i]) * d for d in sub(changed[i], original[i]))

        slope = tuple(Q(rng.randrange(-8, 9), 11) for _ in range(3))
        curvature = tuple(Q(rng.randrange(-8, 9), 7) for _ in range(3))
        m = max(map(abs, curvature))

        def f(x):
            return sum(l * t + k * t * t / 2 for l, k, t in zip(slope, curvature, x, strict=True))

        observed = tuple(f(x) for x in cells)
        downstream = contrast(*observed)
        rect = contrast(*observed[:3], f(shadow))
        moved = observed[3] - f(shadow)
        linear = sum((l + k * t) * v for l, k, t, v in zip(slope, curvature, shadow, c, strict=True))
        assert downstream == rect + moved
        assert rect == sum(k * u * v for k, u, v in zip(curvature, a, b, strict=True))
        assert rect**2 <= m**2 * norm_sq(a) * norm_sq(b)
        assert moved - linear == sum(k * w * w / 2 for k, w in zip(curvature, c, strict=True))
        assert abs(moved - linear) <= m * norm_sq(c) / 2

        errors = tuple(Q(rng.randrange(-8, 9), 13) for _ in range(4))
        alternate = add(observed, errors)
        assert contrast(*alternate) == downstream + contrast(*errors)
        assert abs(contrast(*errors)) <= sum(map(abs, errors))


def witnesses():
    p, q = (Q(1, 3), Q(2, 3)), (Q(2, 3), Q(1, 3))
    v0, v1 = [(Q(2),), (Q(-1),)], [(Q(5),), (Q(-1),)]
    cells = [attention(w, v)[0] for v, w in ((v0, p), (v0, q), (v1, p), (v1, q))]
    assert cells == [0, 1, 1, 3]

    by_curve = {}
    for k in (Q(0), Q(1, 7), Q(1, 6)):
        def f(x):
            return x - k * x**2

        rect = contrast(f(0), f(1), f(1), f(2))
        moved = f(3) - f(2)
        result = contrast(*map(f, cells))
        assert rect == -2*k and moved == 1-5*k and result == 1-7*k
        by_curve[str(k)] = {name: str(value) for name, value in
                            [('downstream', result), ('rectangle', rect), ('transport', moved)]}
    # The independent-per-cell readout error budget can attain the sum with the contrast signs.
    assert contrast(Q(1), Q(-2), Q(-3), Q(4)) == 10
    # For nonzero c, a linear scalar readout attains each side of the finite-Lipschitz interval.
    assert [contrast(*(s*x for x in cells)) for s in (Q(-2), Q(2))] == [-2, 2]
    return {'local_reads': [int(x) for x in cells], 'local_interaction': 1, 'curves': by_curve,
            'finite_lipschitz_interval_extrema_attained': True, 'four_cell_error_budget_attained': True}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--tiny', action='store_true')
    args = parser.parse_args()
    if not args.tiny:
        generated()
    print(json.dumps({'study': 'kam-e516-readout-composition-v1', 'generated_only': True,
                      'rational_attention_readout_rosters': 0 if args.tiny else 4096,
                      'exact_witnesses': witnesses()}, sort_keys=True, separators=(',', ':')))
