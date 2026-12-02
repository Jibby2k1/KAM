"""Generated scalar gate checks for norm restoration and margin guard."""

import json
from math import exp, hypot, isclose
from random import Random


def inner(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def displacement(a, b):
    return hypot(*(x-y for x, y in zip(a, b, strict=True)))


def restore_blend(t, x, y):
    z = [(1-t)*a + t*b for a, b in zip(x, y, strict=True)]
    norm = hypot(*z)
    if not norm:
        return list(x)
    if norm == hypot(*x):
        return z
    ratio = hypot(*x) / norm
    return [ratio * p for p in z]


def main():
    assert __debug__
    rng = Random(581113)
    angles = (0., .001, .01, .05, .25, .5, .75, 1.)
    stable = protected = degeneracies = 0
    for _ in range(64):
        q, x1, x2 = [[rng.randrange(-7, 8) / 4 for i in range(6)] for row in range(3)]
        y1, y2 = [[p / (1 + exp(-p)) for p in x] for x in (x1, x2)]
        for t in angles:
            a = restore_blend(t, x1, y1)
            b = restore_blend(t, x2, y2)
            d1, d2 = displacement(y1, x1), displacement(y2, x2)
            assert isclose(hypot(*a), hypot(*x1), rel_tol=1e-12)
            assert isclose(hypot(*b), hypot(*x2), rel_tol=1e-12)
            assert displacement(a, x1) <= 2*t*d1 + 1e-12
            assert displacement(b, x2) <= 2*t*d2 + 1e-12
            old = inner(q, x1)-inner(q, x2)
            new = inner(q, a)-inner(q, b)
            budget = hypot(*q) * 2*t*(d1+d2)
            assert abs(new-old) <= budget + 1e-12
            if abs(old) > budget + 1e-12:
                assert new * old > 0
                protected += 1
            if not t:
                assert a == x1 and b == x2
            stable += 1
        opposite = [-k for k in x1]
        assert restore_blend(.5, x1, opposite) == x1
        degeneracies += 1
    print(json.dumps({"generated_gate_pairs": stable, "nonzero_margin_certificates": protected,
                      "zero_interpolation_fallbacks": degeneracies}, sort_keys=True))


if __name__ == "__main__":
    main()
