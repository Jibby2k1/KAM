"""Enumerate strict decisions and shared assignment laws with exact fractions."""
from fractions import Fraction as F
from itertools import product
import json


def hit(value):
    return int(value > 0)


def cov(a, b, divisor):
    size = len(a)
    product_sum = sum(x * y for x, y in zip(a, b, strict=True))
    return F(size * product_sum - sum(a) * sum(b), (size * divisor) ** 2)


def decisions():
    canonical = 0
    for a, b, offset in product(range(-3, 4), repeat=3):
        assert F(offset - a + b - offset, 2) == F(b - a, 2)
        canonical += 1
    pair_cases = 0
    sign_examples = set()
    for a, b in product(range(-6, 7), repeat=2):
        d = hit(b) - hit(a)
        fair = F(hit(a) + hit(b), 2)
        gap = hit(F(a + b, 2)) - fair
        assert abs(gap) == F(abs(d), 2)
        if a == 0 or b == 0 or a + b == 0:
            sign_examples.add(gap)
        pair_cases += 1
    assert sign_examples == {F(-1, 2), F(0), F(1, 2)}
    return {'canonical_offset_triples': canonical, 'integer_strict_margin_pairs': pair_cases,
            'tie_including_positive_and_negative_pool_gaps': True}


def assignments(n):
    rows = list(product((0, 1), repeat=n))
    profiles = list(product((-1, 0, 1), repeat=n))
    sums = [sum(d) for d in profiles]
    dot = lambda a, b: sum(x*y for x, y in zip(a, b, strict=True))
    fair = F(1, 2)
    pair_checks = 0
    quota_checks = 0
    for quota in [None, *range(n + 1)]:
        chosen = [a for a in rows if quota is None or sum(a) == quota]
        p = fair if quota is None else F(quota, n)
        cols = list(zip(*chosen, strict=True))
        assert all(F(sum(c), len(chosen)) == p for c in cols)
        var = p * (1 - p)
        off = F(0) if quota is None else -var / (n - 1)
        for i, j in product(range(n), repeat=2):
            assert cov(cols[i], cols[j], 1) == (var if i == j else off)
        scores = [[dot(a, d) for a in chosen] for d in profiles]
        for i, d in enumerate(profiles):
            assigned = F(sum(scores[i]), len(chosen)*n)
            fair_mean = fair * F(sums[i], n)
            delta = assigned - fair_mean
            assert delta == (p - fair) * F(sums[i], n)
            assert abs(delta) <= abs(p - fair) * F(sum(map(abs, d)), n)
            quota_checks += 1
            for j, e in enumerate(profiles):
                want = ((var - off) * dot(d, e) + off * sums[i] * sums[j]) / n**2
                assert cov(scores[i], scores[j], n) == want
                if quota is None:
                    assert abs(want) <= var * F(sum(abs(a*b) for a, b in zip(d, e, strict=True)), n**2)
                pair_checks += 1
    return {'profile_quota_expectations': quota_checks, 'shared_profile_pair_covariances': pair_checks,
            'orientations': len(rows), 'independent_and_exact_fixed_quota_laws': n+2}


def two_item_witnesses():
    exclusive = [(0, 1), (1, 0)]
    d = [a[0] for a in exclusive]
    e = [a[1] for a in exclusive]
    # The readers disagree by orientation on disjoint cases. Quota coupling
    # still gives nonzero panel covariance.
    coupled = cov(d, e, 2)
    assert coupled == F(-1, 16)
    assert cov([0, 0, 1, 1], [0, 1, 0, 1], 2) == 0
    # With globally balanced orientations any quota correction is zero.
    # A particular balanced assignment can still favor the winning view twice.
    actual = F(hit(1) + hit(1), 2)
    fair = (F(hit(1) + hit(-1), 2) + F(hit(-1) + hit(1), 2)) / 2
    assert actual - fair == F(1, 2)
    return {'disjoint_response_fixed_quota_covariance': str(coupled),
            'balanced_realization_can_differ_from_fair_expectation': str(actual - fair)}


if __name__ == '__main__':
    print(json.dumps({'generated_only': True, 'decisions': decisions(), 'assignment_laws': assignments(4),
                      'witnesses': two_item_witnesses()}, sort_keys=True, separators=(',', ':')))
