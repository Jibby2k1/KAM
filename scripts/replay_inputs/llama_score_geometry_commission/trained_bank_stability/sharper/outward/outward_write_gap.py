"""Outward arithmetic for a projected, fixed-key softmax query-ball bound.

Run directly for generated fixtures. Inputs passed to certify_write_gap are
interpreted exactly, including all finite floating-point words. This verifier
keeps the witness and bank fixed, and does not certify the capture pipeline.
"""

from fractions import Fraction
from itertools import combinations
from math import exp, isqrt, lcm
import json

GUARD_BITS = 96
DYADIC_SCALE = 1 << GUARD_BITS
Interval = tuple[Fraction, Fraction]


def exact(value):
    if isinstance(value, (Fraction, int, str)):
        return Fraction(value)
    return Fraction(*value.as_integer_ratio())


def checked_zip(*rows):
    if len({len(row) for row in rows}) > 1:
        raise ValueError("inconsistent bank dimensions")
    return zip(*rows)


def dot(left, right):
    return sum((a * b for a, b in checked_zip(left, right)), Fraction())


def dyadic_floor(x):
    return Fraction((x.numerator * DYADIC_SCALE) // x.denominator, DYADIC_SCALE)


def dyadic_ceil(x):
    return -dyadic_floor(-x)


def sqrt_upper(x):
    scaled = x.numerator * DYADIC_SCALE**2
    root = isqrt(scaled // x.denominator)
    if root**2 * x.denominator < scaled:
        root += 1
    return Fraction(root, DYADIC_SCALE)


def shifted_exponential(score):
    """Enclose exp(score) for a nonpositive exact score."""
    if not score:
        return Fraction(1), Fraction(1)
    if score > 0:
        raise ValueError("the score must be shifted by its exact row maximum")
    if score < -64:
        # e > 2, so exp(score) < exp(-64) < 2**-64.
        return Fraction(), Fraction(1, 1 << 64)
    magnitude = -score
    halvings = 0
    while magnitude > Fraction(1, 2):
        magnitude /= 2
        halvings += 1
    term = total = Fraction(1)
    for index in range(1, 25):
        term = term * magnitude / index
        total += term
    # The ratio between successive terms after degree 25 is at most x/26.
    tail = (term * magnitude / 25) / (1 - magnitude / 26)
    lower, upper = dyadic_floor(total), dyadic_ceil(total + tail)
    for _ in range(halvings):
        lower, upper = dyadic_floor(lower**2), dyadic_ceil(upper**2)
    return dyadic_floor(1 / upper), dyadic_ceil(1 / lower)


def probabilities(scores):
    peak = max(scores)
    weights = [shifted_exponential(score - peak) for score in scores]
    lower_sum = sum(lower for lower, _ in weights)
    upper_sum = sum(upper for _, upper in weights)
    return [(lower / upper_sum, upper / lower_sum) for lower, upper in weights]


def expectation(values, probability_intervals):
    lower = upper = Fraction()
    for value, (p_lower, p_upper) in checked_zip(values, probability_intervals):
        if value < 0:
            p_lower, p_upper = p_upper, p_lower
        lower += value * p_lower
        upper += value * p_upper
    return lower, upper


def product(a: Interval, b: Interval) -> Interval:
    corners = tuple(x * y for x in a for y in b)
    return min(corners), max(corners)


def diameter_squared(keys):
    # Integer lifting makes the exact all-pairs sum practical for dyadic grids.
    denominator = lcm(*(key.denominator for row in keys for key in row))
    lifted = [[key.numerator * (denominator // key.denominator) for key in row]
              for row in keys]
    squared = max((sum((a - b)**2 for a, b in checked_zip(left, right))
                   for left, right in combinations(lifted, 2)), default=0)
    return Fraction(squared, denominator**2)


def certify_write_gap(keys, values, output_projection, query, scale, metric,
                      witness, radius_fractions):
    """Return rational lower write-gap bounds for a common fixed bank.

    Projection rows index the output coordinates. The candidate direction is
    normalized using an exact outward norm bound, so its prior computation may
    use any arithmetic. For radii r*||query||, the verified projected support
    is anchor_upper + R*gradient_upper + R**2*payoff_span*key_diameter**2/8.
    """
    keys = [list(map(exact, row)) for row in keys]
    values = [list(map(exact, row)) for row in values]
    projection = [[exact(cell) for cell in row] for row in output_projection]
    query, metric, witness = (list(map(exact, row)) for row in (query, metric, witness))
    scale = exact(scale)
    if not keys or scale <= 0 or any(weight <= 0 for weight in metric):
        raise ValueError("a nonempty bank and positive scale and metric are required")
    norm_upper = sqrt_upper(dot(witness, witness))
    if norm_upper == 0:
        raise ValueError("the witness direction must be nonzero")
    unit_witness = [coordinate / norm_upper for coordinate in witness]
    payload_witness = [dot(unit_witness, column) for column in checked_zip(*projection)]
    payoffs = [dot(value, payload_witness) for value in values]

    dot_scores = [scale * dot(key, query) for key in keys]
    radial_scores = [-scale / 2 * dot(metric, [(k - q)**2 for k, q in
                                                checked_zip(key, query)])
                     for key in keys]
    dot_bounds = probabilities(dot_scores)
    radial_bounds = probabilities(radial_scores)
    target_lower, _ = expectation(payoffs, radial_bounds)
    anchor_expectation = expectation(payoffs, dot_bounds)

    gradient_component_bounds = []
    for coordinate in checked_zip(*keys):
        key_mean = expectation(coordinate, dot_bounds)
        value_times_key = [y * k for y, k in checked_zip(payoffs, coordinate)]
        lower, upper = expectation(value_times_key, dot_bounds)
        product_lower, product_upper = product(anchor_expectation, key_mean)
        gradient_component_bounds.append(scale * max(abs(lower - product_upper),
                                                     abs(upper - product_lower)))
    gradient_upper = sqrt_upper(dot(gradient_component_bounds, gradient_component_bounds))
    curvature_upper = (max(payoffs) - min(payoffs)) * scale**2 * diameter_squared(keys) / 8
    query_norm_upper = sqrt_upper(dot(query, query))
    center_gap_lower = target_lower - anchor_expectation[1]

    residuals = {}
    for radius_fraction in map(exact, radius_fractions):
        if radius_fraction < 0:
            raise ValueError("radius fractions must be nonnegative")
        radius_upper = radius_fraction * query_norm_upper
        residuals[radius_fraction] = (center_gap_lower - radius_upper * gradient_upper
                                      - radius_upper**2 * curvature_upper)
    return residuals


def fixture():
    # For keys 0 and 2, the target's first-slot weight is logistic(1) when
    # q=1/2. A dot query around q=1/2 cannot obtain that radial target.
    args = ([[0], [2]], [[1], [0]], [[1]], [0.5], 1, [1], [0.75])
    gaps = certify_write_gap(*args, ["0", "0.02", "1", "4"])
    analytical = lambda a: 1 / (1 + exp(-a))
    for fraction in gaps:
        endpoint = analytical(1) - analytical(-1 + float(fraction))
        assert float(gaps[fraction]) <= endpoint + 1e-15
    assert gaps[Fraction(0)] > Fraction(46, 100)
    assert gaps[Fraction("0.02")] > Fraction(45, 100)
    assert gaps[Fraction(4)] < 0
    reversed_gaps = certify_write_gap(*args[:-1], [-0.75], [0])
    assert reversed_gaps[0] < 0

    # Explicitly exercise quantized values, projection and off-axis direction.
    rounded = certify_write_gap([[0, 0], [2, Fraction(1, 512)]],
                                [[Fraction(511, 512), 0], [0, 0]],
                                [[Fraction(4095, 4096), 0], [0, 1]],
                                [0.5, 0], Fraction(1, 2), [1, 1.5], [0.9, 0.1],
                                ["0.01"])
    assert rounded[Fraction("0.01")] > Fraction(24, 100)
    print(json.dumps({"scope": "generated fixtures only",
                      "scalar_gap_lower_illustration": {
                          str(radius): float(dyadic_floor(gap)) for radius, gap in gaps.items()},
                      "rounded_gap_lower_illustration": float(dyadic_floor(next(iter(rounded.values()))))},
                     sort_keys=True))


if __name__ == "__main__":
    fixture()
