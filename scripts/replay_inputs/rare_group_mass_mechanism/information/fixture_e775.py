"""Check log identities exactly as rational coefficients of prime logarithms."""

from collections import Counter
from fractions import Fraction as F
from itertools import product
import json


def factors(n):
    result = Counter()
    i = 2
    while i * i <= n:
        while n % i == 0:
            result[i] += 1
            n //= i
        i += 1
    if n > 1:
        result[n] += 1
    return result


def log_ratio(a):
    signature = factors(a.numerator)
    signature.subtract(factors(a.denominator))
    return signature


def expression(*terms):
    result = Counter()
    for scale, argument in terms:
        for base, exponent in log_ratio(argument).items():
            result[base] += scale * exponent
    return {base: exponent for base, exponent in result.items() if exponent}


def normalize(words):
    return tuple(F(x, sum(words)) for x in words)


counts = Counter(group_KL=0, slot_NLL=0, conditional_preservation=0, additional_mass_KL=0)
for stock in product(range(1, 4), repeat=4):
    p = normalize(stock)
    for changed in [(2, 7, 3, 1), (6, 1, 1, 4), (1, 2, 6, 1)]:
        q = normalize(changed)
        for mask in range(1, 15):
            inside = tuple(bool(mask & (1 << i)) for i in range(4))
            P = sum(p[i] for i in range(4) if inside[i])
            Q = sum(q[i] for i in range(4) if inside[i])
            scale = tuple(P / Q if z else (1 - P) / (1 - Q) for z in inside)
            r = tuple(qi * si for qi, si in zip(q, scale, strict=True))
            assert sum(r) == 1 and sum(r[i] for i in range(4) if inside[i]) == P
            slot_delta = expression(*[(p[i], p[i] / q[i]) for i in range(4)],
                                    *[(-p[i], p[i] / r[i]) for i in range(4)])
            assert slot_delta == expression((P, P / Q), (1 - P, (1 - P) / (1 - Q)))
            counts["group_KL"] += 1
            for i in range(4):
                assert r[i] / (P if inside[i] else 1 - P) == q[i] / (Q if inside[i] else 1 - Q)
                assert expression((-1, q[i]), (1, r[i])) == expression((1, scale[i]))
                counts["conditional_preservation"] += 1
                counts["slot_NLL"] += 1
            for a in (F(1, 7), F(4, 7)):
                alt = tuple(q[i] * (a / Q if inside[i] else (1 - a) / (1 - Q)) for i in range(4))
                excess = expression(*[(p[i], p[i] / alt[i]) for i in range(4)],
                                    *[(-p[i], p[i] / r[i]) for i in range(4)])
                assert excess == expression((P, P / a), (1-P, (1-P) / (1-a)))
                counts["additional_mass_KL"] += 1

print(json.dumps(counts, sort_keys=True, separators=(",", ":")))
