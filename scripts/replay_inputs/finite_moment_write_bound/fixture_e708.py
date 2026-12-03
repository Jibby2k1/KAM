"""Independent exact rational controls and high-precision entropy diagnostics."""
from decimal import Decimal, localcontext
from fractions import Fraction as Q
import json
import random


def add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def scale(a, x):
    return tuple(a * y for y in x)


def write(p, v):
    return tuple(sum(a * x for a, x in zip(p, col, strict=True)) for col in zip(*v))


def norm2(v):
    return sum(x * x for x in v)


def diameter2(v):
    return max(norm2(sub(x, y)) for x in v for y in v)


def tv(p, r):
    return sum(abs(a - b) for a, b in zip(p, r, strict=True)) / 2


def rational_distribution(rng, n):
    weights = [rng.randrange(1, 1000) for _ in range(n)]
    return [Q(w, sum(weights)) for w in weights]


def coupling_case(p, r, values):
    rises = [max(a-b, 0) for a, b in zip(p, r, strict=True)]
    falls = [max(b-a, 0) for a, b in zip(p, r, strict=True)]
    t = tv(p, r)
    assert sum(rises) == sum(falls) == t
    weights = [a*b for a in rises for b in falls]
    displacement = [sub(x, y) for x in values for y in values]
    gap = sub(write(p, values), write(r, values))
    assert sum(weights) == t*t
    assert write(weights, displacement) == scale(t, gap)
    assert norm2(gap) <= diameter2(values) * t*t


def as_decimal(r):
    return Decimal(r.numerator) / Decimal(r.denominator)


def kl(p, r):
    return sum(x * (x.ln() - y.ln()) for x, y in zip(
        map(as_decimal, p), map(as_decimal, r), strict=True
    ))


def entropy_case(p, r):
    div = kl(p, r)
    rise = [(x, y) for x, y in zip(p, r, strict=True) if y < x]
    fall = [(x, y) for x, y in zip(p, r, strict=True) if x <= y]
    if not rise:
        assert p == r and div == 0
        return
    a, b = tuple(map(sum, zip(*rise)))
    a_not, b_not = tuple(map(sum, zip(*fall)))
    assert a + a_not == b + b_not == 1 and a-b == tv(p, r)
    binary = kl((a, a_not), (b, b_not))
    tolerance = Decimal("1e-70")
    assert div + tolerance >= binary >= as_decimal(2 * (a-b)**2) - tolerance


def report():
    rng = random.Random(708023)
    fixed_keys = [(Q(-1), Q(0)), (Q(1), Q(0)), (Q(0), Q(-1)), (Q(0), Q(1))]
    residuals = [(Q(1), Q(0)), (Q(1), Q(0)), (Q(0), Q(0)), (Q(0), Q(0))]
    bias = Q(500), Q(-300)

    def affine(k):
        return add(bias, (60*k[0] + 10*k[1], -20*k[0] + 70*k[1]))

    affine_values = [affine(k) for k in fixed_keys]
    values = [add(x, y) for x, y in zip(affine_values, residuals, strict=True)]
    p = [Q(3, 8), Q(1, 4), Q(1, 8), Q(1, 4)]
    r = [a - b for a, b in zip(p, (Q(1, 16), Q(1, 16), Q(-1, 16), Q(-1, 16)), strict=True)]
    assert sum(p) == sum(r) == 1 and write(p, fixed_keys) == write(r, fixed_keys)
    assert write(p, affine_values) == write(r, affine_values)
    assert sub(write(p, values), write(r, values)) == sub(write(p, residuals), write(r, residuals))
    assert norm2(sub(write(p, values), write(r, values))) == diameter2(residuals) * tv(p, r)**2
    coupling_case(p, r, residuals)
    coupling_case(p, r, values)

    sharp_p, sharp_r = [Q(3,4), Q(1,4)], [Q(1,4), Q(3,4)]
    sharp_vals = [(Q(3), Q(4)), (Q(0), Q(0))]
    assert norm2(sub(write(sharp_p, sharp_vals), write(sharp_r, sharp_vals))) == Q(25,4)
    assert diameter2(sharp_vals) * tv(sharp_p, sharp_r)**2 == Q(25,4)
    coupling_case(sharp_p, sharp_r, sharp_vals)
    coupling_case(sharp_r, sharp_r, sharp_vals)

    with localcontext() as ctx:
        ctx.prec = 80
        for _ in range(256):
            n = rng.randrange(2, 14)
            a, b = rational_distribution(rng, n), rational_distribution(rng, n)
            v = [tuple(Q(rng.randrange(-30,31), rng.randrange(1,20)) for _ in range(3)) for _ in range(n)]
            coupling_case(a, b, v)
            entropy_case(a, b)
        entropy_case(sharp_r, sharp_r)
        entropy_case((Q(1, 10**20), Q(10**20-1, 10**20)), (Q(3,4), Q(1,4)))
        small = Q(1,10**9)
        div = kl((Q(1,2) + small, Q(1,2) - small), (Q(1,2), Q(1,2)))
        ratio = div / as_decimal(2 * small**2)
        assert Decimal(1) < ratio < Decimal(1)+Decimal("1e-18")
        return {
            "study": "kam-e708-finite-moment-write-bound-v1",
            "exact": {
                "random_rational_coupling_cases": 256,
                "affine_key_moment_equal_example": True,
                "affine_key_moment_equal_example_tv": str(tv(p, r)),
                "original_value_diameter_squared": str(diameter2(values)),
                "residual_value_diameter_squared": str(diameter2(residuals)),
                "two_site_sharpness_norm_squared": "25/4",
                "zero_tv_exact": True,
            },
            "decimal_diagnostics": {
                "precision_digits": ctx.prec,
                "random_finite_logsum_and_pinsker_cases": 256,
                "zero_and_skewed_cases": 2,
                "binary_near_equality_ratio_24dp": str(ratio.quantize(Decimal("1e-24"))),
            },
        }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
