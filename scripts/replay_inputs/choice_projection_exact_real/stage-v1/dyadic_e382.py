"""Exact finite BF16 dot sums and conditional FP32 reduction intervals."""
from dataclasses import dataclass


SIGN = 1 << 15
INFINITY = 0x7F80
FP32_MANTISSA_SCALE = 1 << 24


def decode_bits(bits):
    exponent, fraction = (bits >> 7) & 255, bits & 127
    if exponent == 255:
        raise ValueError("nonfinite BF16 argument")
    mantissa = fraction if exponent == 0 else 128 + fraction
    return (-mantissa if bits & SIGN else mantissa), (-133 if exponent == 0 else exponent - 134)


def floor_binary_ratio(numerator, denominator):
    order = numerator.bit_length() - denominator.bit_length()
    if order >= 0:
        return order - int(numerator < denominator << order)
    return order - int(numerator << -order < denominator)


def round_bf16(numerator, exponent, denominator=1):
    """Encode numerator × 2^exponent / denominator with nearest-even rounding."""
    if denominator <= 0:
        raise ValueError("nonpositive exact scale")
    sign = SIGN if numerator < 0 else 0
    numerator = abs(numerator)
    if not numerator:
        return 0
    order = floor_binary_ratio(numerator, denominator) + exponent
    if order > 127:
        return sign | INFINITY
    unit = max(-133, order - 7)
    adjust = exponent - unit
    if adjust < 0:
        denominator <<= -adjust
    else:
        numerator <<= adjust
    mantissa, extra = divmod(numerator, denominator)
    twice = extra << 1
    mantissa += int(twice > denominator or (twice == denominator and mantissa % 2 == 1))
    if mantissa < 128:
        return sign | mantissa
    if mantissa == 256:
        unit += 1
        mantissa = 128
    encoded_exponent = unit + 134
    if encoded_exponent >= 255:
        return sign | INFINITY
    return sign | (encoded_exponent << 7) | (mantissa - 128)


@dataclass(frozen=True)
class ExactDot:
    numerator: int
    absolute_numerator: int
    exponent: int
    terms: int

    def nearest(self):
        return round_bf16(self.numerator, self.exponent)

    def bracket(self):
        # Positive and negative rounded sums remain multiples of the common
        # grid. Keep at least a factor two below the FP32 overflow threshold.
        if (not self.absolute_numerator or not self.numerator or self.exponent < -126
                or self.absolute_numerator.bit_length() - 1 + self.exponent >= 126):
            return "outside-model", None
        path = self.terms - 1
        denominator = FP32_MANTISSA_SCALE - path
        if not 0 <= path < FP32_MANTISSA_SCALE // 2:
            return "outside-model", None
        center = self.numerator * denominator
        error = self.absolute_numerator * path
        low = round_bf16(center - error, self.exponent, denominator)
        high = round_bf16(center + error, self.exponent, denominator)
        if low == high and low not in (0, SIGN, INFINITY, SIGN | INFINITY):
            return "certified", low
        return "ambiguous", None


def dot(a, b):
    # Buckets aggregate exactly on each native exponent before conversion.
    left, right = tuple(a), tuple(b)
    if not left or len(left) != len(right):
        raise ValueError("incompatible BF16 dot")
    sums, absolutes = {}, {}
    for (m, e), (n, f) in zip(left, right, strict=True):
        product, exponent = m * n, e + f
        if product:
            sums[exponent] = sums.get(exponent, 0) + product
            absolutes[exponent] = absolutes.get(exponent, 0) + abs(product)
    if not sums:
        return ExactDot(0, 0, 0, len(left))
    minimum = min(sums)
    return ExactDot(sum(v << (k - minimum) for k, v in sums.items()),
                    sum(v << (k - minimum) for k, v in absolutes.items()), minimum, len(left))
