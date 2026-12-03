"""Independent numerical exercises for the scratch outward verifier."""

from decimal import Decimal, localcontext
from fractions import Fraction
from math import exp, sqrt
from random import Random
from time import perf_counter

from outward_write_gap import certify_write_gap, shifted_exponential


def as_decimal(value):
    return Decimal(value.numerator) / Decimal(value.denominator)


def exp_checks(rng):
    inputs = [Fraction(0), Fraction(-64), Fraction(-65), Fraction(-1, 1024)]
    inputs += [Fraction(-rng.randrange(65536), 1024) for _ in range(300)]
    with localcontext() as context:
        context.prec = 100
        for x in inputs:
            lower, upper = shifted_exponential(x)
            reference = as_decimal(x).exp()
            assert as_decimal(lower) <= reference <= as_decimal(upper)


def fdot(left, right):
    return sum(a * b for a, b in zip(left, right))


def fmean(payoffs, scores):
    peak = max(scores)
    weights = [exp(score - peak) for score in scores]
    return fdot(payoffs, weights) / sum(weights)


def fprepass(keys, values, projection, query, scale, metric, witness):
    norm = sqrt(fdot(witness, witness))
    u = [x / norm for x in witness]
    payload_witness = [fdot(u, column) for column in zip(*projection)]
    payoffs = [fdot(value, payload_witness) for value in values]
    target = fmean(payoffs, [-scale / 2 * fdot(metric, [(k-q)**2 for k, q in zip(key, query)])
                             for key in keys])
    center = fmean(payoffs, [scale * fdot(key, query) for key in keys])
    if target < center:
        return [-x for x in witness], [-x for x in payoffs], -target
    return witness, payoffs, target


def ball_checks(rng):
    for _ in range(24):
        keys = [[rng.randint(-2048, 2048)/512 for _ in range(8)] for row in range(24)]
        values = [[rng.randint(-512, 512)/512 for _ in range(8)] for row in range(24)]
        projection = [[rng.randint(-1024, 1024)/4096 for _ in range(8)] for row in range(13)]
        query = [rng.randint(-1024, 1024)/512 for _ in range(8)]
        witness = [rng.random() - 0.5 for _ in range(13)]
        metric = [0.5 + j/7 for j in range(8)]
        scale, fraction = 0.3535533905932738, Fraction("0.01")
        witness, payoffs, target = fprepass(keys, values, projection, query, scale, metric, witness)
        verified = float(certify_write_gap(keys, values, projection, query, scale, metric, witness,
                                           [fraction])[fraction])
        radius = float(fraction) * sqrt(fdot(query, query))
        for _ in range(100):
            direction = [rng.gauss(0, 1) for j in query]
            scale_direction = radius / sqrt(fdot(direction, direction))
            candidate = [q + d * scale_direction for q, d in zip(query, direction)]
            rival = fmean(payoffs, [scale * fdot(key, candidate) for key in keys])
            assert verified <= target - rival + 1e-12


def rough_full_shape(rng):
    width, slots, out_dim = 128, 256, 4096
    rand_grid = lambda shape, step: [[rng.randint(-256, 255) / step for _ in range(shape[1])]
                                    for row in range(shape[0])]
    keys = rand_grid((slots, width), 512)
    values = rand_grid((slots, width), 512)
    projection = rand_grid((out_dim, width), 4096)
    query = rand_grid((1, width), 512)[0]
    witness = rand_grid((1, out_dim), 512)[0]
    metric = [0.5 + j/(width-1) for j in range(width)]
    scale = width**-.5
    witness, _, _ = fprepass(keys, values, projection, query, scale, metric, witness)
    start = perf_counter()
    radii = [Fraction(x) for x in ("0.001", "0.002", "0.005", "0.01", "0.1")]
    verified = certify_write_gap(keys, values, projection, query, scale, metric, witness, radii)
    assert list(verified) == radii
    print(f"generated full-shape replay wall time {perf_counter()-start:.2f}s")


if __name__ == "__main__":
    rng = Random(8064126)
    exp_checks(rng)
    ball_checks(rng)
    print("304 Decimal exponent comparisons and 2,400 sampled dot queries passed")
    rough_full_shape(rng)
