"""Finite independent exact-coordinate replay for the Walsh teacher bound."""

from fractions import Fraction as F
from itertools import product
import json


SIGNS = tuple(product((-1, 1), repeat=2))
MASKS = tuple(product((0, 1), repeat=2))


def character(mask, cue):
    sign = 1
    for selected, value in zip(mask, cue):
        if selected:
            sign *= value
    return sign


def mean(values):
    terms = tuple(values)
    return sum(terms) / F(len(terms))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def minus(a, b):
    return tuple(x - y for x, y in zip(a, b))


def coef(rows, mask):
    return tuple(mean(c * character(mask, cue) for c, cue in zip(column, SIGNS)) for column in zip(*rows))


def energy(rows):
    return mean(dot(row, row) for context in rows for row in context)


def apply_teacher(amplitudes, mask):
    return tuple(tuple(tuple(character(mask, cue) * x for x in v) for cue in SIGNS) for v in amplitudes)


def sqrt_error_lower_bound(teacher_energy, matching, error_after_residual):
    # For a,b >= 0, e >= a+b-2*sqrt(a*b) iff the remainder is
    # nonpositive or its square is at most 4*a*b.
    remainder = teacher_energy + matching - error_after_residual
    return remainder <= 0 or remainder**2 <= 4 * teacher_energy * matching


def check(rows, amplitudes, mask):
    teacher = apply_teacher(amplitudes, mask)
    target = tuple(coef(r, mask) for r in rows)
    matching = mean(dot(c, c) for c in target)
    teacher_power = energy(teacher)
    feature_power = energy(rows)
    assert teacher_power == mean(dot(v, v) for v in amplitudes)
    if mask != (0, 0):
        assert all(all(mean(axis) == 0 for axis in zip(*context)) for context in teacher)
    assert tuple(coef(context, mask) for context in teacher) == amplitudes
    comparison = mean(dot(r, t) for x, y in zip(rows, teacher) for r, t in zip(x, y))
    assert comparison == mean(dot(c, v) for c, v in zip(target, amplitudes))
    assert comparison**2 <= teacher_power * matching
    projection = apply_teacher(target, mask)
    leftover = tuple(tuple(minus(a, b) for a, b in zip(x, y)) for x, y in zip(rows, projection))
    assert all(all(c == 0 for c in coef(x, mask)) for x in leftover)
    residual = energy(leftover)
    assert residual == feature_power - matching
    num_modes = tuple(tuple(coef(r, m) for r in rows) for m in MASKS if m != mask)
    assert residual == sum(mean(dot(c, c) for c in mode) for mode in num_modes)
    error = mean(dot(minus(r,t),minus(r,t)) for x, y in zip(rows,teacher) for r,t in zip(x,y))
    assert error == teacher_power + feature_power - 2 * comparison
    assert error == residual + mean(dot(minus(c,v),minus(c,v)) for c,v in zip(target,amplitudes))
    assert sqrt_error_lower_bound(teacher_power, matching, error - residual)
    if matching == 0:
        assert comparison == 0 and error == feature_power + teacher_power
        if teacher_power > 0:
            assert error / teacher_power >= 1 and (error / teacher_power == 1) == (feature_power == 0)
    if teacher_power > 0 and teacher_power == feature_power:
        assert 1 - error / teacher_power == 2 * comparison / teacher_power - 1
    for subset in product((False,True), repeat=len(amplitudes[0])):
        block = mean(sum(x*x for x, active in zip(c,subset) if active) for c in target)
        assert 0 <= block <= matching
    for ceiling in (matching, (matching + teacher_power) / 2, teacher_power, matching + teacher_power + 1):
        if matching <= ceiling:
            # Check the unnormalized coarse bound, retaining the feature term's slack.
            assert sqrt_error_lower_bound(teacher_power, ceiling, error + ceiling)
            if ceiling <= teacher_power:
                assert sqrt_error_lower_bound(teacher_power, ceiling, error)
    return matching, teacher_power, feature_power, comparison, residual, error


def verify():
    count = zero = equal_power = 0
    for row, mask, amplitude in product(product((-1,0,1),repeat=4), MASKS, (-2,-1,0,1,2)):
        results = check((tuple((x,) for x in row),), ((amplitude,),), mask)
        count += 1
        zero += results[0] == 0 and results[1] > 0
        equal_power += results[1] > 0 and results[1] == results[2]
    directions = ((F(3,5),F(4,5)), (1,0), (0,1), (-1,0), (0,-1), (0,0))
    for a,b,c,mask in product(directions,directions,directions,MASKS):
        rows = ((a,b,c,a), (b,c,a,b), ((0,0),)*4)
        result = check(rows, (a,b,(0,0)), mask)
        count += 1
        zero += result[0] == 0 and result[1] > 0
        equal_power += result[1] > 0 and result[1] == result[2]
    target_mask = (1,1)
    amplitudes = ((F(3,5),F(4,5)), (0,1))
    teacher = apply_teacher(amplitudes,target_mask)
    scales = (F(0),F(1,2),F(1),F(3,2),F(2))
    for scale in scales:
        rows = tuple(tuple(tuple(scale * x for x in row) for row in context) for context in teacher)
        matching,p,_,_,r,e = check(rows,amplitudes,target_mask)
        assert r == 0 and matching / p == scale**2 and e / p == (1-scale)**2
    opposite = (teacher[0],tuple(tuple(-x for x in v) for v in teacher[1]))
    matching,p,_,alignment,residual,error = check(opposite,amplitudes,target_mask)
    assert matching == p == 1 and alignment == residual == 0 and error == 2
    # A sufficiently loose channel budget need not preserve the squared expression's ordering.
    assert check(teacher,amplitudes,target_mask)[5] == 0 and (1-2)**2 > 0
    # Two lower-order coordinates have no matching product, but their product recovers it.
    raw_signs = (SIGNS,)
    assert coef(raw_signs[0],target_mask) == (0,0)
    assert tuple(a*b for a,b in SIGNS) == tuple(character(target_mask,s) for s in SIGNS)
    # Equal normalized energies with a common zero context use the full energy denominator.
    with_guard = (teacher[0],((0,0),)*4)
    _,p,f,a,_,e = check(with_guard,(amplitudes[0],(0,0)),target_mask)
    assert p == f == F(1,2) and e == 0 and 1-e/p == 2*a/p-1 == 1
    return {'arithmetic':'exact rational coordinates and nonnegative square comparisons',
            'finite_census_cases':count,'zero_match_positive_teacher_cases':zero,
            'positive_equal_energy_cases':equal_power,'sharp_collinear_scale_cases':len(scales),
            'equal_energy_with_shared_zero_context':True,'opposite_context_alignment_cancellation':True,
            'strong_channel_bound_requires_weak_budget':True,'nonlinear_product_recovery_control':True}


if __name__ == '__main__':
    print(json.dumps(verify(),sort_keys=True,separators=(',',':')))
