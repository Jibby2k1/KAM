"""Exact integer implementation of the frozen E371 stopping rule."""
from dataclasses import dataclass
from fractions import Fraction
from numbers import Real


VIEW_ORDER = tuple("letter-" + x for x in ("012", "120", "201", "021", "102", "210"))
Q = 1 << 133
NINE_Q = 9 * Q
MAX_BF16_UNITS = 255 << 253


def bf16_units(value):
    """Map one already-representable finite BF16 value onto exact 2^-133 units."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("E384_expected_real_bf16_scalar")
    try:
        numerator, denominator = value.as_integer_ratio()
    except (AttributeError, OverflowError, ValueError) as error:
        raise ValueError("E384_expected_finite_bf16_scalar") from error
    units, leftover = divmod(numerator * Q, denominator)
    magnitude = abs(units)
    extra = max(magnitude.bit_length() - 8, 0)
    if leftover or magnitude > MAX_BF16_UNITS or (magnitude >> extra) << extra != magnitude:
        raise ValueError("E384_logit_is_not_exact_bf16")
    return units


def triplet(logits):
    try:
        a, b, c = logits
    except (TypeError, ValueError) as error:
        raise ValueError("E384_expected_three_canonical_candidate_logits") from error
    return bf16_units(a), bf16_units(b), bf16_units(c)


def rational_parts(value):
    if type(value) not in (int, Fraction):
        raise ValueError("E384_expected_exact_rational_parameter")
    return value.numerator, value.denominator


def first_max(values):
    a, b, c = values
    if a >= b and a >= c:
        return 0
    return 1 if b >= c else 2


@dataclass(slots=True)
class _State:
    totals: tuple[int, int, int]
    views: int
    sum_multiplier: int
    initial_prediction: tuple[int, int, int]
    radius_multiplier: int
    radius_bound: int | None


def start(first_three_logits, beta, radius):
    """Create state from exactly three observed triplets in E371 view order."""
    try:
        first, second, third = first_three_logits
    except (TypeError, ValueError) as error:
        raise ValueError("E384_expected_exactly_three_initial_views") from error
    n, d = rational_parts(beta)
    r, s = (0, 1) if radius is None else rational_parts(radius)
    if r < 0:
        raise ValueError("E384_radius_must_be_nonnegative")
    x, y, z = triplet(first), triplet(second), triplet(third)
    totals = tuple(a + b + c for a, b, c in zip(x, y, z, strict=True))
    grand = sum(totals)
    center = tuple(3 * column - grand for column in totals)
    scale = max(NINE_Q, *(abs(column) for column in center))
    return _State(totals, 3, 9 * d, tuple(n * column for column in center),
                  s, None if radius is None else 6 * r * scale * d)


def decide(state):
    """Return (canonical candidate index, views consumed) or request one more."""
    if state.views == 6:
        return first_max(state.totals), 6
    if state.radius_bound is None:
        return None
    missing = 6 - state.views
    proxy = tuple(state.sum_multiplier * total + missing * predicted
                  for total, predicted in zip(state.totals, state.initial_prediction, strict=True))
    winner = first_max(proxy)
    for rival in range(3):
        if rival != winner:
            gap = (proxy[winner] - proxy[rival]) * state.radius_multiplier
            if gap < state.radius_bound or (rival < winner and gap == state.radius_bound):
                return None
    return winner, state.views


def append(state, next_logits):
    """Consume the next canonical triplet after a None response, returning state."""
    if not 3 <= state.views < 6:
        raise ValueError("E384_cannot_append_after_sixth_view")
    values = triplet(next_logits)
    state.totals = tuple(a + b for a, b in zip(state.totals, values, strict=True))
    state.views += 1
    return state
