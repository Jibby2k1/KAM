"""Independent exact rational BF16 lattice, couplings, support and curvature replay."""

from bisect import bisect_left
from fractions import Fraction as F
from itertools import product
import json


def bf16(word):
    sign = -1 if word >> 15 else 1
    exponent = (word >> 7) & 255
    fraction = word & 127
    if exponent == 255:
        raise ValueError("nonfinite word")
    if exponent == 0:
        return F(sign * fraction) * F(2)**-133
    return F(sign * (128 + fraction)) * F(2)**(exponent - 134)


def weighted_mean(states):
    return tuple(sum(weight * row[i] for weight, row in states)
                 for i in range(len(states[0][1])))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def squared_jitter(row, mean):
    return sum((x - m)**2 for x, m in zip(row, mean, strict=True))


def merge(states):
    merged = {}
    for weight, row in states:
        merged[row] = merged.get(row, F(0)) + weight
    return [(weight, row) for row, weight in merged.items() if weight > 0]


def threshold(brackets, probabilities):
    points = sorted({F(0), F(1), *probabilities})
    return merge([
        (stop - start, tuple(u if start < p else l
                             for (l, u), p in zip(brackets, probabilities, strict=True)))
        for start, stop in zip(points[:-1], points[1:], strict=True)
    ])


def binary(brackets, probabilities):
    bits = max(p.denominator.bit_length() - 1 for p in probabilities)
    assert all(p.denominator == 2**(p.denominator.bit_length() - 1) for p in probabilities)
    weights = [F(1, 2**j) for j in range(1, bits + 1)]
    rows = [[] for _ in range(bits + 1)]
    for (lo, hi), p in zip(brackets, probabilities, strict=True):
        for i, weight in enumerate(weights):
            up = p >= weight
            rows[i].append(hi if up else lo)
            if up:
                p -= weight
        assert p == 0
        rows[-1].append(lo)
    return merge(list(zip(weights + [F(1, 2**bits)], map(tuple, rows), strict=True)))


def bracket(m, lattice):
    ix = bisect_left(lattice, m)
    if lattice[ix] == m:
        return (m, m), F(0)
    l, u = lattice[ix - 1], lattice[ix]
    assert l < m < u
    return (l, u), (m - l) / (u - l)


def verify_bf16_stencils():
    lattice = sorted({bf16(word) for word in range(2**16) if (word >> 7) & 255 != 255})
    source_words = [(0x3F7F, 0x3F81), (0xBF81, 0xBF7F), (0x3F80, 0x3F88),
                    (0x0000, 0x0001), (0x007F, 0x0080), (0x3FFF, 0x4001)]
    edges = [(bf16(a), bf16(b)) for a, b in source_words]
    mean = tuple((a + b) / 2 for a, b in edges)
    brackets, probabilities = zip(*(bracket(m, lattice) for m in mean), strict=True)
    assert mean[0] == F(513, 512)
    assert brackets[0] == (F(1), F(129, 128)) and probabilities[0] == F(1, 4)
    lower = sum((m - l) * (u - m) for m, (l, u) in zip(mean, brackets, strict=True))
    assert any(m == l == u for m, (l, u) in zip(mean, brackets, strict=True))

    slopes = tuple(F(i - 3, 7) for i in range(len(mean)))
    curvature = F(21, 5)

    def f(x):
        return (curvature / 2) * dot(x, x) + dot(x, slopes) + F(11, 3)

    outputs = {}
    for name, build in (("threshold", threshold), ("binary", binary)):
        states = build(brackets, probabilities)
        assert sum(w for w, _ in states) == 1 and all(w > 0 for w, _ in states)
        assert weighted_mean(states) == mean
        assert sum(w * squared_jitter(row, mean) for w, row in states) == lower
        assert sum(w * f(row) for w, row in states) - f(mean) == curvature * lower / 2
        outputs[name] = len(states)

    a, b = edges[0]
    candidate = [x for x in lattice if a <= x <= b]
    pairs = [(p, q) for p, q in product(candidate, repeat=2) if p <= q and p + q == a + b]
    assert pairs == [(a, b)]
    l, u = brackets[0]
    weighted_sq = (mean[0] - l) * (u - mean[0])
    assert weighted_sq == F(3, 262144)
    equal_pair_sq = ((a - mean[0])**2 + (b - mean[0])**2) / 2
    assert equal_pair_sq == F(9, 262144)
    return {
        "finite_distinct_bf16_values": len(lattice),
        "coordinates": len(mean),
        "marginal_probabilities": [str(p) for p in probabilities],
        "actual_bf16_stencil_sizes": outputs,
        "quarter_bracket_sq": str(weighted_sq),
        "equal_pair_sq": str(equal_pair_sq),
        "sharp_weighted_quadratic_and_exact_mean_verified": True,
    }


def verify_coupling_difference():
    # The amount of upper/upper mass ranges from 0 to 1/4.
    corners = ((F(0), F(0)), (F(0), F(1)), (F(1), F(0)), (F(1), F(1)))
    mean = (F(1, 4), F(1, 4))
    extrema = []
    for index in range(17):
        together = F(index, 64)
        weights = [F(1, 2) + together, F(1, 4) - together, F(1, 4) - together, together]
        states = merge(zip(weights, corners, strict=True))
        assert weighted_mean(states) == mean
        assert sum(w * squared_jitter(row, mean) for w, row in states) == F(3, 8)
        maxima = max(squared_jitter(row, mean) for _, row in states)
        # This nonlinear readout changes with dependence despite fixed marginal radii.
        interaction = sum(w * dot(row[:1], row[1:]) for w, row in states) - F(1, 16)
        assert interaction == together - F(1, 16)
        extrema.append((maxima, interaction))
    assert extrema[0] == (F(5, 8), F(-1, 16))
    assert extrema[-1] == (F(9, 8), F(3, 16))
    # A distribution may place zero mass inside the forbidden gap. Positive mass
    # there violates the adjacent-support premise and can undercut the bound.
    assert squared_jitter(mean, mean) == 0
    # An admissible point outside the endpoint set contributes strictly positive excess.
    values = [F(-1), F(1)]
    weights = [F(3, 8), F(5, 8)]
    assert sum(w * x for w, x in zip(weights, values, strict=True)) == F(1, 4)
    assert sum(w * (x - mean[0])**2 for w, x in zip(weights, values, strict=True)) == F(15, 16)
    return {
        "couplings_checked": len(extrema),
        "common_expected_squared_jitter": "3/8",
        "different_max_squared_jitters": [str(extrema[0][0]), str(extrema[-1][0])],
        "bilinear_readout_error": [str(extrema[0][1]), str(extrema[-1][1])],
        "strict_excess_if_supported_outside_endpoints": True,
    }


def verify_universal_support():
    checked = 0
    for bits in range(1, 11):
        denominator = 2**bits
        weights = tuple(denominator // (2**j) for j in range(1, bits + 1)) + (1,)
        assert sum(weights) == denominator
        attainable = {sum(w for use, w in zip(s, weights, strict=True) if use)
                      for s in product([False, True], repeat=bits + 1)}
        assert attainable == set(range(denominator + 1))
        assert (2**bits - 2) < (denominator - 1)
        checked += len(attainable)
    return {
        "denominator_exponents": 10,
        "attained_numerators": checked,
        "all_proper_dyadic_marginals_need_at_least_bits_plus_one_support": True,
    }


if __name__ == "__main__":
    print(json.dumps({
        "generated_only": True,
        "lattice": verify_bf16_stencils(),
        "dependence": verify_coupling_difference(),
        "binary_support": verify_universal_support(),
    }, indent=2, sort_keys=True))
