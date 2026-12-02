"""Independent Fraction and adjacent-code oracles for the generated exact dot."""
from bisect import bisect_left
from fractions import Fraction
import random

from dyadic_e382 import INFINITY, SIGN, decode_bits, dot, round_bf16


def reference_value(bits):
    e, f = bits // 128 % 256, bits % 128
    value = Fraction(f, 128) * Fraction(2) ** -126 if e == 0 else (
        1 + Fraction(f, 128)) * Fraction(2) ** (e - 127)
    return -value if bits >= SIGN else value


POSITIVE = [reference_value(bits) for bits in range(INFINITY)]
VIRTUAL_OVERFLOW = Fraction(2)**128


def nearest(value):
    sign = SIGN if value < 0 else 0
    value = abs(value)
    above = bisect_left(POSITIVE, value)
    if above == 0:
        return sign
    upper = POSITIVE[above] if above < INFINITY else VIRTUAL_OVERFLOW
    if value >= upper:
        return sign | above
    previous = POSITIVE[above - 1]
    lower_gap, higher_gap = value - previous, upper - value
    if lower_gap < higher_gap or (lower_gap == higher_gap and above % 2 == 1):
        return sign | (above - 1)
    return sign | above


def ratio(value):
    return round_bf16(value.numerator, 0, value.denominator)


def main():
    for bits in [*range(INFINITY), *range(SIGN, SIGN + INFINITY)]:
        n, exponent = decode_bits(bits)
        assert n * Fraction(2) ** exponent == reference_value(bits)
        assert round_bf16(n, exponent) == (0 if bits == SIGN else bits)
    boundaries = 0
    for below, low in enumerate(POSITIVE):
        high = POSITIVE[below+1] if below+1 < INFINITY else VIRTUAL_OVERFLOW
        midpoint, shift = (low+high)/2, (high-low)/17
        for value in (midpoint-shift, midpoint, midpoint+shift):
            for candidate in (value, -value):
                assert ratio(candidate) == nearest(candidate)
                boundaries += 1

    gen = random.Random(382139)
    spans = [0, SIGN, 0x0001, 0x007F, 0x0080, 0x3AD3, 0x3F80, 0xBF80, 0x3FC0, 0x3FD0, 0xC020, 0x7F20]
    admissible = 0
    for index in range(384):
        size = gen.randint(1,64)
        domain = spans if index % 3 else spans[5:-1]
        x, y = ([gen.choice(domain) for _ in range(size)] for _ in range(2))
        answer = dot(map(decode_bits, x), map(decode_bits, y))
        products = [reference_value(a) * reference_value(b) for a, b in zip(x, y, strict=True)]
        s, a = sum(products), sum(map(abs, products))
        unit = Fraction(2)**answer.exponent
        assert answer.numerator*unit == s and answer.absolute_numerator*unit == a
        assert answer.nearest() == nearest(s)
        kind, pinned = answer.bracket()
        if kind != "outside-model":
            admissible += 1
            gamma = Fraction(size-1, (1<<24) - size + 1)
            pair = nearest(s-gamma*a), nearest(s+gamma*a)
            certified = pair[0] == pair[1] and pair[0] not in (0, SIGN, INFINITY, SIGN | INFINITY)
            assert (kind == "certified") == certified
            assert not certified or pinned == pair[0]
    assert admissible > 70

    midpoint = dot([decode_bits(0x3F80), decode_bits(0x3F80)],
                   [decode_bits(0x3F80), decode_bits(0x3B80)])
    assert midpoint.nearest() == 0x3F80 and midpoint.bracket() == ("ambiguous", None)
    payload = dot([decode_bits(0x3F80)]*4096, [decode_bits(0x3F80)]*4096)
    assert payload.nearest() == 0x4580 and payload.bracket() == ("certified", 0x4580)
    assert dot([(1, -133)], [(1, -133)]).bracket() == ("outside-model", None)
    assert dot([(1,0), (1,0)], [(1,0), (-1,0)]).nearest() == 0
    print(f"All 65280 finite bit encodings, {boundaries} adjacent-code checks, 384 exact dots and bracket fixtures pass.")


if __name__ == "__main__":
    main()
