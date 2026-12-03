"""Exact-rational intervals for the shared-potential logistic counterexample."""

from dataclasses import dataclass
from fractions import Fraction as Q
from collections import Counter
import json


@dataclass(frozen=True)
class Enclosure:
    lo: Q
    hi: Q

    def __post_init__(self):
        assert self.lo <= self.hi

    def __add__(self, other):
        return Enclosure(self.lo+other.lo, self.hi+other.hi)

    def __sub__(self, other):
        return Enclosure(self.lo-other.hi, self.hi-other.lo)

    def scale(self, x):
        ends = (x*self.lo, x*self.hi)
        return Enclosure(min(ends), max(ends))

    def wire(self):
        return [str(self.lo), str(self.hi)]

    def decimal_outward(self):
        # Keep the readable decimal summary inside the exact rational audit.
        grid = 10**10
        lo = self.lo*grid // 1
        hi = -(-self.hi*grid // 1)
        return Enclosure(Q(lo, grid), Q(hi, grid)).wire()


def point(value):
    return Enclosure(value, value)


def round_out(box, bits=104):
    grid = 1 << bits
    return Enclosure(Q(box.lo*grid // 1, grid), Q(-(-box.hi*grid // 1), grid))


def exp_positive(x):
    """Range reduce to [0,1]. Bound Taylor's positive tail by a geometric sum."""
    assert 0 <= x <= 64
    counter = 0
    while x > 1:
        x /= 2
        counter += 1
    term = total = Q(1)
    order = 32
    for n in range(1, order+1):
        term *= x/n
        total += term
    tail = term*x/(order+1)/(1 - x/(order+2))
    enclosure = round_out(Enclosure(total, total+tail))
    for _ in range(counter):
        enclosure = round_out(Enclosure(enclosure.lo**2, enclosure.hi**2))
    return enclosure


def tanh_at(t):
    if t < 0:
        return tanh_at(-t).scale(-1)
    e = exp_positive(2*t)
    ratio = lambda u: (u-1)/(u+1)
    return Enclosure(ratio(e.lo), ratio(e.hi))


def tanh_on(box):
    return Enclosure(tanh_at(box.lo).lo, tanh_at(box.hi).hi)


def signal(t, multiplier):
    return point(t) + tanh_at(t/8).scale(multiplier)


def bisect_certified(function, lo, hi, bits):
    """An increasing function with secant slope at least one in both lanes."""
    assert function(lo).hi <= 0 <= function(hi).lo
    for _ in range(bits):
        center = (lo+hi)/2
        enclosure = function(center)
        if enclosure.hi < 0:
            lo = center
        elif enclosure.lo > 0:
            hi = center
        else:
            return Enclosure(max(lo, center-enclosure.hi), min(hi, center-enclosure.lo))
    return Enclosure(lo, hi)


def inverse_signal(rhs, multiplier):
    if rhs == 0:
        return point(Q(0))
    return bisect_certified(lambda t: signal(t, multiplier) - point(rhs),
                            min(Q(0), rhs), max(Q(0), rhs), 49)


def q_equation(q, k):
    x = inverse_signal(2-q, Q(2))
    y = inverse_signal(1-q, Q(1))
    return point(q) - tanh_on((x+y).scale(k)).scale(2/k)


def stationary(k):
    q = bisect_certified(lambda t: q_equation(t, k), Q(0), 2/k, 42)
    x = Enclosure(inverse_signal(2-q.hi, Q(2)).lo, inverse_signal(2-q.lo, Q(2)).hi)
    y = Enclosure(inverse_signal(1-q.hi, Q(1)).lo, inverse_signal(1-q.lo, Q(1)).hi)
    for val, n, target in ((x, 2, 2), (y, 1, 1)):
        r = Enclosure(signal(val.lo, Q(n)).lo, signal(val.hi, Q(n)).hi) + q - point(Q(target))
        assert r.lo <= 0 <= r.hi
    anchor = tanh_on((x+y).scale(k)).scale(2/k) - q
    assert anchor.lo <= 0 <= anchor.hi
    assert max(v.hi-v.lo for v in (x,y,q)) < Q(1,10**10)
    return x, y, q


def exposure_rows(k, sign):
    return (
        ((sign*Q(1,4), Q(0)), Q(16)),
        ((Q(0), sign*Q(1,4)), Q(8)),
        ((2*k, 2*k), 1/k**2),
        ((-2*k,-2*k), 1/k**2),
    )


def exact_initial(rows):
    # The unanchored softplus derivatives at zero are -1/2 and 1/4.
    d = tuple(sum(w*v[i]/2 for v,w in rows) for i in (0,1))
    h = tuple(tuple(int(i == j) + sum(w*v[i]*v[j]/4 for v,w in rows)
                    for j in (0,1)) for i in (0,1))
    return d,h


def test_feature_bags():
    neg = lambda v: tuple(-x for x in v)
    h,e = (Q(2), Q(-1,3)), (Q(1,7),Q(2))
    plus = [tuple(a+branch*b for a,b in zip(h,e,strict=True)) for branch in (-1,1)]
    minus = [tuple(a+branch*b for a,b in zip(neg(h),e,strict=True)) for branch in (-1,1)]
    assert Counter(neg(v) for v in plus) == Counter(minus)
    expected_hessian = ((Q(13,4),Q(2)),(Q(2),Q(25,8)))
    for k in (Q(1), Q(4)):
        rows = exposure_rows(k,1)
        opposite = exposure_rows(k,-1)
        unoriented = lambda data: Counter((min(v, neg(v)),w) for v,w in data)
        assert unoriented(rows) == unoriented(opposite)
        assert exact_initial(rows) == ((Q(2),Q(1)), expected_hessian)
        assert exact_initial(opposite) == ((Q(-2),Q(-1)), expected_hessian)
    return [[str(v) for v in row] for row in expected_hessian]


def run():
    assert exp_positive(Q(4,3)).lo > 3
    assert exp_positive(Q(1,6)).hi < Q(7,5)
    Hessian = test_feature_bags()
    first, second = (stationary(Q(k)) for k in (1,4))
    assert first[1].hi < 0 < second[1].lo
    return {
        "study": "e681-identical-initial-logistic-jet",
        "generated_only": True,
        "exact_positive_schedule_initial_descent": ["2","1"],
        "same_initial_hessian": Hessian,
        "within_regime_unoriented_weighted_feature_bags_equal": True,
        "matched_rectangle_opposite_feature_bag": True,
        "rigorous_exp_constant_checks": 2,
        "stationary_gradient_component_enclosed_zero_each_lane": True,
        "unique_fit_witnesses": {str(k): {
            key: {"rational_enclosure":box.wire(), "readable_enclosure":box.decimal_outward()}
            for key,box in zip(("x","y","q"), row, strict=True)
        } for k,row in ((1,first),(4,second))},
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
