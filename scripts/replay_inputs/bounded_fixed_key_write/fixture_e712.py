"""Independent rational controls for the bounded-query certificate."""
from fractions import Fraction as Q
import json
import random


def expectation(p, x):
    return sum(a*b for a, b in zip(p, x, strict=True))


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def score_moments(p, k, v):
    m, e = expectation(p, k), expectation(p, v)
    variance = expectation(p, [(x-m)**2 for x in k])
    slope = expectation(p, [(f-e)*(x-m) for f, x in zip(v, k, strict=True)])
    curvature = expectation(p, [(f-e)*(x-m)**2 for f, x in zip(v, k, strict=True)])
    return m, e, variance, slope, curvature


def rational_tilts():
    """Use exact x=e^q and integer keys. Differentiate the rational moment formula."""
    rng = random.Random(712019)
    for _ in range(256):
        n = rng.randrange(2, 15)
        keys = [rng.randrange(-5, 6) for _ in range(n)]
        values = [Q(rng.randrange(-40, 41), rng.randrange(1, 19)) for _ in range(n)]
        x = Q(rng.randrange(1, 13), rng.randrange(1, 13))
        bases = [Q(rng.randrange(1, 101), rng.randrange(1, 11)) for _ in range(n)]
        weights = [b*x**k for b, k in zip(bases, keys, strict=True)]
        mass = sum(weights)
        p = [a/mass for a in weights]
        m, value, var, slope, curvature = score_moments(p, keys, values)
        k2 = [k*k for k in keys]
        kf = [k*f for k, f in zip(keys, values, strict=True)]
        k2f = [k*k*f for k, f in zip(keys, values, strict=True)]
        raw_second = expectation(p, k2f) - value*expectation(p, k2) - 2*m*slope
        assert slope == expectation(p, kf)-m*value
        assert curvature == raw_second
        low, high = min(keys), max(keys)
        f_range = max(values)-min(values)
        assert 0 <= var <= (high-m)*(m-low) <= Q((high-low)**2, 4)
        assert abs(curvature) <= f_range*var <= f_range*Q((high-low)**2, 4)
        assert var <= max(abs(k-m) for k in keys)**2
    return 256


def linear_witnesses():
    """Pythagorean integer directions keep the normalized witnesses exactly rational."""
    cases = 0
    for first, second, length in [(3,4,5),(5,12,13),(8,15,17),(7,24,25),(0,0,0)]:
        for sign in [-1,1]:
            for radius in [Q(0), Q(1,3), Q(5,4), Q(12,5)]:
                grad = (sign*first, second)
                u = tuple(Q(0) if length == 0 else radius*g/length for g in grad)
                assert dot(u, u) <= radius**2 and dot(grad, u) == radius*length
                for i in range(-4,5):
                    for j in range(-4,5):
                        test = radius*i/4, radius*j/4
                        if dot(test,test) <= radius**2:
                            assert dot(grad,test) <= radius*length
                cases += 1
    return cases


def two_point():
    sigmoid_x = lambda x: x/(1+x)
    target = Q(4,5)
    boundary = sigmoid_x(Q(2))
    assert target - boundary == Q(2,15)
    for i in range(1001):
        x = Q(1,2)+Q(3*i,2000)
        assert sigmoid_x(x) <= boundary
        assert abs(target-sigmoid_x(x)) >= target-boundary
    assert sigmoid_x(Q(4)) == target
    mean, _, var, slope, curvature = score_moments([Q(1,2)]*2, [0,1], [0,1])
    assert mean == Q(1,2) and var == Q(1,4) and slope == Q(1,4) and curvature == 0
    # Positive geometric tail on the series log 2 = 2 atanh(1/3).
    z, depth = Q(1,3), 16
    log_low = 2*sum(z**(2*i+1)/(2*i+1) for i in range(depth))
    log_high = log_low+2*z**(2*depth+1)/((2*depth+1)*(1-z*z))
    tay_upper = Q(1,2)+log_high/4+log_high**2/8
    assert tay_upper < Q(734,1000) < target
    return {
        "boundary_maximum": str(boundary),
        "global_target": str(target),
        "exact_ball_distance": str(target-boundary),
        "certified_taylor_distance_gt": str(Q(33,500)),
        "ball_exponent_grid_checked": 1001,
        "tangent_slope": str(slope),
        "variance_range_bound_attained": True,
    }


def report():
    return {
        "study": "kam-e712-bounded-fixed-key-write-v1",
        "exact_rational_score_moment_cases": rational_tilts(),
        "exact_sharp_tangent_witness_cases": linear_witnesses(),
        "two_point": two_point(),
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
