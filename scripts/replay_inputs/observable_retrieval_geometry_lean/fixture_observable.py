"""Check exact finite gauges and weight envelopes, plus high-precision KL examples."""
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from itertools import product
import json


def inner(a, b):
    return sum(x * y for x, y in zip(a, b))


def moment(p, a):
    return inner(p, a)


def covariance(p, a, b):
    return sum(pi * (ai - moment(p, a)) * (bi - moment(p, b))
               for pi, ai, bi in zip(p, a, b))


def loss(p, a, center):
    return sum(pi * (ai - center) ** 2 for pi, ai in zip(p, a))


def move(matrix, values):
    return tuple(inner(row, values) for row in matrix)


def transpose(matrix):
    return tuple(zip(*matrix))


def exact_gauges():
    keys = [(Q(1), Q(0)), (Q(0), Q(1)), (Q(0), Q(0))]
    probability = (Q(1, 3),) * 3
    gram = ((Q(2, 9), Q(-1, 9)), (Q(-1, 9), Q(2, 9)))
    base = [(Q(a, 2), Q(b, 3)) for a, b in product(range(-4, 5), repeat=2)]
    count = 0
    for s, h in product((Q(1, 16), Q(1), Q(16), Q(4096)), (Q(-3), Q(0), Q(5))):
        gauge = ((s, h), (Q(0), Q(1)))
        inverse = ((1 / s, -h / s), (Q(0), Q(1)))
        keys_changed = [move(transpose(inverse), x) for x in keys]
        for direction in base:
            original = [inner(k, direction) for k in keys]
            projected = [inner(k, move(gauge, direction)) for k in keys_changed]
            assert original == projected
            assert covariance(probability, original, original) == inner(direction, move(gram, direction))
            assert covariance(probability, projected, projected) == inner(direction, move(gram, direction))
            count += 1
    assert inner((Q(4096), Q(0)), (Q(4096), Q(0))) == 16777216
    assert covariance(probability, (Q(1), Q(0), Q(0)), (Q(1), Q(0), Q(0))) == Q(2, 9)
    return count


def rational_tables():
    count = 0
    for integer_weights in product(range(1, 4), repeat=3):
        p = tuple(Q(i, sum(integer_weights)) for i in integer_weights)
        for a in product(range(-2, 3), repeat=3):
            v = covariance(p, a, a)
            assert v >= 0 and (v == 0) == (len(set(a)) == 1)
            for c in (Q(-3, 5), Q(0), Q(4, 3)):
                assert loss(p, a, c) == v + (moment(p, a) - c) ** 2
            count += 1
    return count


def tilts():
    count = analytic = 0
    with localcontext() as context:
        context.prec = 75
        decimal = lambda x: Decimal(x.numerator) / Decimal(x.denominator)
        for p, a, base in product(((Q(1, 3),) * 3, (Q(1, 16), Q(1, 4), Q(11, 16))),
                                   tuple(product(range(-2, 3), repeat=3)), (Q(17, 16), Q(2), Q(4))):
            base_variance = covariance(p, a, a)
            lo, hi = min(a), max(a)
            for t in range(4):
                unnormalized = [pi * base ** (t * ai) for pi, ai in zip(p, a)]
                partition = sum(unnormalized)
                assert base ** (t * lo) <= partition <= base ** (t * hi)
                result = [x / partition for x in unnormalized]
                low, high = base ** (t * (lo - hi)), base ** (t * (hi - lo))
                assert all(low*x <= y <= high*x for x, y in zip(p, result))
                assert low * base_variance <= covariance(result, a, a) <= high * base_variance
                count += 1
                if t != 1:
                    continue
                log_base = decimal(base).ln()
                direct = sum(decimal(x) * decimal(x / y).ln() for x, y in zip(p, result))
                partition_form = decimal(partition).ln() - decimal(moment(p, a)) * log_base
                variance_form = decimal(base_variance) * log_base ** 2
                assert abs(direct - partition_form) < Decimal("1e-69")
                assert decimal(low) * variance_form / 2 - Decimal("1e-69") <= direct
                assert direct <= decimal(high) * variance_form / 2 + Decimal("1e-69")
                analytic += 1
    return count, analytic


def main():
    gauge = exact_gauges()
    algebra = rational_tables()
    weight, kl = tilts()
    print(json.dumps({"gauge_rational_directions":gauge,"variance_rational_tables":algebra,
                      "tilt_probability_variance_rational_checks":weight,"high_precision_KL_checks":kl,
                      "KL_decimal_digits":75,"model_or_native_source_used":False},
                     sort_keys=True,separators=(",",":")))


if __name__ == "__main__":
    main()
