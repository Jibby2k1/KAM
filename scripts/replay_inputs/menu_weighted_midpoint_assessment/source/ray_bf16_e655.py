"""Exact BF16 donor-ray arithmetic. Values use integer units of 2**-133."""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction


def unit_value(word):
    if type(word) is not int or not 0 <= word <= 0xffff:
        raise ValueError("bf16-word-range")
    exponent = (word >> 7) & 0xff
    significand = word & 0x7f
    if exponent == 0xff:
        raise ValueError("bf16-nonfinite")
    magnitude = significand if exponent == 0 else (128 + significand) << (exponent - 1)
    return -magnitude if word & 0x8000 else magnitude


FINITE_WORDS = {unit_value(word): word for word in range(0x10000)
                if ((word >> 7) & 0xff) != 0xff and word != 0x8000}
VALUES = tuple(sorted(FINITE_WORDS))


def round_units(numerator, denominator):
    """Round an exact unit ratio to an encoded finite BF16 nearest-even value."""
    if type(numerator) is not int or type(denominator) is not int or denominator <= 0:
        raise ValueError("exact-coordinate-ratio")
    if not VALUES[0] * denominator <= numerator <= VALUES[-1] * denominator:
        raise ValueError("exact-coordinate-outside-finite-range")
    lower = bisect_right(VALUES, numerator // denominator) - 1
    below = VALUES[lower]
    if below * denominator == numerator:
        return FINITE_WORDS[below]
    above = VALUES[lower + 1]
    d_left = numerator - below * denominator
    d_right = above * denominator - numerator
    nearest = min((below, above), key=lambda v: (
        d_left if v == below else d_right, FINITE_WORDS[v] & 1,
    ))
    if nearest == 0 and numerator < 0:
        return 0x8000
    return FINITE_WORDS[nearest]


def interpolate(host, donor, numerator, denominator=4):
    start, stop = unit_value(host), unit_value(donor)
    if type(numerator) is not int or type(denominator) is not int or not 0 <= numerator <= denominator or denominator < 1:
        raise ValueError("non-extrapolating-dose")
    if numerator == 0 or host == donor:
        return host
    if numerator == denominator:
        return donor
    return round_units((denominator - numerator) * start + numerator * stop, denominator)


def exponent_bands():
    # Each closed interval contains the multiples of its power-of-two step.
    positive_normal = tuple((128 << e, 255 << e, 1 << e) for e in range(254))
    negative_normal = tuple((-high, -low, step) for low, high, step in reversed(positive_normal))
    return negative_normal + ((-127, -1, 1), (0, 127, 1)) + positive_normal


BANDS = exponent_bands()
MINIMA = tuple(entry[0] for entry in BANDS)
MAXIMA = tuple(entry[1] for entry in BANDS)


def midpoint_pair(host, donor):
    """Nearest finite BF16 pair in the endpoint interval with exact sum h+d."""
    h, d = unit_value(host), unit_value(donor)
    low, high = sorted((h, d))
    if low == high:
        # Preserve both zero signs if the endpoints differ in representation.
        return host, donor
    total = h + d
    left_limit = total // 2
    right_limit = -(-total // 2)
    left = bisect_right(MINIMA, left_limit) - 1
    right = bisect_left(MAXIMA, right_limit)
    while left >= 0 and right < len(BANDS):
        x_min, x_max, step_x = BANDS[left]
        y_min, y_max, step_y = BANDS[right]
        interval_l = max(low, x_min, total - y_max)
        interval_h = min(left_limit, x_max, total - y_min)
        # x ≡ 0 mod step_x and x ≡ total mod step_y. Both steps
        # are powers of two, so the smaller modulus must divide total.
        if interval_l <= interval_h and total % min(step_x, step_y) == 0:
            modulus = max(step_x, step_y)
            residue = total % step_y if step_y > step_x else 0
            x = interval_h - ((interval_h - residue) % modulus)
            if x >= interval_l:
                y = total - x
                def exact_word(value):
                    if value == h:
                        return host
                    if value == d:
                        return donor
                    return FINITE_WORDS[value]
                return exact_word(x), exact_word(y)
        reflected_min = total - y_max
        if x_min >= reflected_min:
            left -= 1
        if reflected_min >= x_min:
            right += 1
    raise AssertionError("host and donor must always supply a valid pair")


@dataclass(frozen=True)
class Diagnostics:
    raw_squared: int
    dot: int
    edit_squared: int
    projected_dose: Fraction | None
    normal_squared: Fraction | None
    point_error_squared: Fraction
    signed_zero_only_mismatch: bool


def measure(host, donor, write, alpha):
    if not (len(host) == len(donor) == len(write) and host):
        raise ValueError("band-shape")
    if not isinstance(alpha, Fraction) or not 0 <= alpha <= 1:
        raise ValueError("exact-finite-dose")
    raw = tuple(unit_value(d)-unit_value(h) for h, d in zip(host, donor, strict=True))
    applied = tuple(unit_value(w)-unit_value(h) for h, w in zip(host, write, strict=True))
    rr = sum(u*u for u in raw)
    dd = sum(v*v for v in applied)
    dot = sum(u*v for u, v in zip(raw, applied, strict=True))
    point_error = sum((v-alpha*u)**2 for u, v in zip(raw, applied, strict=True))
    if rr == 0:
        return Diagnostics(0, dot, dd, None, None, point_error, tuple(host) != tuple(donor))
    tau = Fraction(dot, rr)
    normal = dd - Fraction(dot*dot, rr)
    if normal < 0 or point_error != (tau-alpha)**2*rr + normal:
        raise AssertionError("exact-orthogonal-decomposition")
    return Diagnostics(rr, dot, dd, tau, normal, point_error, False)


def jitter_radius_squared(host, donor, plus, minus):
    if not (len(host) == len(donor) == len(plus) == len(minus) and host):
        raise ValueError("band-shape")
    squared = 0
    for h, d, p, q in zip(host, donor, plus, minus, strict=True):
        h, d, p, q = (unit_value(v) for v in (h, d, p, q))
        lo, hi = sorted((h,d))
        if p+q != h+d or not (lo <= p <= hi and lo <= q <= hi):
            raise ValueError("invalid-midpoint-balance")
        squared += (p-q)**2
    return Fraction(squared, 4)
