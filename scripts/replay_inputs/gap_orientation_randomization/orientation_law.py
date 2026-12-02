"""Exact finite coalitional orientation distributions with no source dependencies."""
from collections import Counter
from fractions import Fraction
from math import comb, sqrt


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate(forward, mirror):
    n = len(forward)
    need(n > 0 and len(mirror) == n and all(x in (0, 1) for x in (*forward, *mirror)),
         'two complete binary potential outcome vectors required')
    return n


def correctness_counts(forward, mirror):
    validate(forward, mirror)
    pairs = Counter(zip(forward, mirror, strict=True))
    return {'both_correct': pairs[1, 1], 'forward_only_correct': pairs[1, 0],
            'mirror_only_correct': pairs[0, 1], 'neither_correct': pairs[0, 0]}


def independent_law(counts):
    both = counts['both_correct']
    variable = counts['forward_only_correct'] + counts['mirror_only_correct']
    return {both + i: comb(variable, i) for i in range(variable + 1)}, 2 ** variable


def fixed_law(counts, mirror_count):
    left, right = counts['forward_only_correct'], counts['mirror_only_correct']
    both, neither = counts['both_correct'], counts['neither_correct']
    invariant = both + neither
    n = invariant + left + right
    need(n > 0 and type(mirror_count) is int and 0 <= mirror_count <= n, 'invalid exact mirror-count support')
    coef = Counter()
    for f in range(max(0, mirror_count - right - invariant), min(left, mirror_count) + 1):
        for m in range(max(0, mirror_count - f - invariant), min(right, mirror_count - f) + 1):
            q = mirror_count - f - m
            successes = both + left - f + m
            coef[successes] += comb(left, f) * comb(right, m) * comb(invariant, q)
    denom = comb(n, mirror_count)
    need(sum(coef.values()) == denom, 'exact allocation mass does not normalize')
    return dict(coef), denom


def select(forward, mirror, assignment):
    need(len(forward) == len(mirror) == len(assignment) and all(x in (0, 1) for x in assignment),
         'assignment shape or orientation coding differs')
    return sum(m if a else f for f, m, a in zip(forward, mirror, assignment, strict=True))


def discrete_quantile(law, denominator, alpha):
    accumulated = 0
    for key, mass in sorted(law.items()):
        accumulated += mass
        if accumulated * alpha.denominator >= denominator * alpha.numerator:
            return key
    raise ValueError('invalid discrete percentile')


def tail(law, denom, observed):
    lower = sum(w for x, w in law.items() if x <= observed)
    upper = sum(w for x, w in law.items() if x >= observed)
    return {'p_at_or_below': float(Fraction(lower, denom)), 'p_at_or_above': float(Fraction(upper, denom)),
            'p_exact_tie': float(Fraction(law.get(observed, 0), denom))}


def describe_law(law, denominator, n, pooled, observations, margin):
    need(sum(law.values()) == denominator, 'distribution improperly normalized')
    expected = Fraction(sum(k * mass for k, mass in law.items()), denominator)
    second = Fraction(sum(k * k * mass for k, mass in law.items()), denominator)
    variance = second - expected * expected
    in_band = sum(weight for successes, weight in law.items()
                  if abs(successes - pooled) * margin.denominator < n * margin.numerator)
    lo, hi = (discrete_quantile(law, denominator, alpha) for alpha in (Fraction(1, 40), Fraction(39, 40)))
    return {'expected_correct': float(expected), 'expected_accuracy': float(expected / n),
            'success_support': [min(law), max(law)], 'nonzero_mass_support_size': len(law),
            'central_95_discrete_correct_count': [lo, hi], 'sd_accuracy': sqrt(float(variance)) / n,
            'strict_point_margin_around_pool_probability': float(Fraction(in_band, denominator)),
            'observed_inclusive_tails': {k: tail(law, denominator, v) for k, v in observations.items()}}


def assess(forward, mirror, pooled, assignments, balanced, margin=Fraction(1, 20)):
    n = validate(forward, mirror)
    need(len(pooled) == n and all(x in (0, 1) for x in pooled), 'incomplete fixed pooled potential outcome')
    need(set(assignments) == {'e209_exact_balance', 'e248_opaque_hash'} and sum(assignments['e209_exact_balance']) == balanced,
         'exact balance assignment missing')
    counts = correctness_counts(forward, mirror)
    reference = sum(pooled)
    observations = {key: select(forward, mirror, vector) for key, vector in assignments.items()}
    mirror_observed = sum(assignments['e248_opaque_hash'])
    expected = Fraction(2 * counts['both_correct'] + counts['forward_only_correct'] + counts['mirror_only_correct'], 2)
    by_observed_quota = Fraction(sum(forward)) + Fraction(mirror_observed, n) * (sum(mirror) - sum(forward))
    laws = {'independent_fair': independent_law(counts), 'uniform_exact_balance': fixed_law(counts, balanced),
            'uniform_conditional_on_e248_mirror_count': fixed_law(counts, mirror_observed)}
    summary = {key: describe_law(law, mass, n, reference, observations, margin) for key, (law, mass) in laws.items()}
    need(summary['independent_fair']['expected_correct'] == float(expected) and
         summary['uniform_exact_balance']['expected_correct'] == float(expected), 'ideal uniform assignment expectations differ')
    need(summary['uniform_conditional_on_e248_mirror_count']['expected_correct'] == float(by_observed_quota),
         'conditional orientation quota expectation differs')
    return {'cases': n, 'potential_correctness': counts, 'pooled_correct': reference,
            'always_forward_correct': sum(forward), 'always_mirror_correct': sum(mirror),
            'fair_expected_correct': float(expected), 'fair_expected_minus_pool_accuracy': float((expected - reference) / n),
            'assignments': {key: {'mirror_count': sum(vector), 'correct': observations[key],
                                  'accuracy_minus_pooled': float(Fraction(observations[key] - reference, n)),
                                  'accuracy_minus_fair_expected': float((observations[key] - expected) / n)}
                            for key, vector in assignments.items()},
            'e248_global_quota_minus_fair_expected_accuracy': float((by_observed_quota - expected) / n),
            'e248_realized_minus_matching_quota_expected_accuracy': float((observations['e248_opaque_hash'] - by_observed_quota) / n),
            'exact_orientation_laws': summary}


def shared_moments(arms, assignments, balanced):
    """Statistics for the fixed equal-arm scalar under one shared bit per case."""
    k = len(arms)
    need(k > 0, 'shared-arm scalar requires a nonempty arm set')
    n = len(arms[0][0])
    need(all(validate(f, m) == n and len(p) == n for f, m, p in arms), 'unaligned fixed shared-arm row panel')
    f = [sum(row) for row in zip(*(row[0] for row in arms), strict=True)]
    m = [sum(row) for row in zip(*(row[1] for row in arms), strict=True)]
    deltas = [r - l for l, r in zip(f, m, strict=True)]
    delta_sum, squares = sum(deltas), sum(d * d for d in deltas)
    pooled = sum(sum(row[2]) for row in arms)
    n_outcomes = k * n
    expectation = Fraction(sum(f) + sum(m), 2)

    def moment_given_fixed(q):
        p = Fraction(q, n)
        expected_counts = sum(f) + p * delta_sum
        if n == 1:
            var = Fraction(0)
        else:
            var = (p * (1 - p) / (n - 1)) * (n * squares - delta_sum ** 2)
        return {'expected_accuracy': float(expected_counts / n_outcomes), 'variance_accuracy': float(var / n_outcomes ** 2)}

    return {'equal_fixed_arm_count': k, 'cases': n, 'pool_accuracy': pooled / n_outcomes,
            'fair_expected_accuracy': float(expectation / n_outcomes),
            'fair_expected_minus_pool_accuracy': float((expectation - pooled) / n_outcomes),
            'independent_fair_shared_assignment_variance_accuracy': float(Fraction(squares, 4 * n_outcomes ** 2)),
            'fixed_balanced_shared_assignment_moments': moment_given_fixed(balanced),
            'fixed_opaque_mirror_count_shared_assignment_moments': moment_given_fixed(sum(assignments['e248_opaque_hash'])),
            'realized_assignments': {label: {'accuracy_equal_arm': select(f, m, x) / n_outcomes,
                                             'accuracy_minus_pool': (select(f, m, x) - pooled) / n_outcomes,
                                             'accuracy_minus_expected': float((select(f, m, x) - expectation) / n_outcomes)}
                                     for label, x in assignments.items()}}
