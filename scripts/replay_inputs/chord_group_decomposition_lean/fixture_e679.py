#!/usr/bin/env python3
"""Independent exact arithmetic fixtures for the group chord decomposition."""

from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
import json


HALF = Q(1, 2)
SIGNS = (-1, 1)
SYMMETRIC_ROUNDING_BRACKET = (-HALF, HALF)


def joint(first, second, masses):
    support = tuple(product(first, second))
    assert len(support) == len(masses) and all(p >= 0 for p in masses) and sum(masses) == 1
    return dict(zip(support, masses, strict=True))


def marginals(law):
    left, right = defaultdict(Q), defaultdict(Q)
    for (x, y), mass in law.items():
        left[x] += mass
        right[y] += mass
    return left, right


def independent(left, right):
    return {(x, y): p*q for x, p in left.items() for y, q in right.items()}


def expect(law, f):
    return sum((p * f(x, y) for (x, y), p in law.items()), Q())


def means(law):
    return expect(law, lambda x, y: x), expect(law, lambda x, y: y)


def contrast(values):
    a, b, c, d = values
    return a-b-c+d


def finite_partition(f, endpoint_law, center_law, center_choices=None):
    end_a, end_b = marginals(endpoint_law)
    physical_a, physical_b = marginals(center_law)
    center_a, center_b = center_choices or (physical_a, physical_b)
    ee = expect(independent(end_a, end_b), f)
    ce = expect(independent(center_a, end_b), f)
    ec = expect(independent(end_a, center_b), f)
    cc = expect(independent(center_a, center_b), f)
    endpoint = expect(endpoint_law, f)
    physical = expect(center_law, f)

    first_a, second_a = ee-ce, ec-cc
    first_b, second_b = ee-ec, ce-cc
    left = (first_a+second_a)/2
    right = (first_b+second_b)/2
    start_shift = endpoint-ee
    center_shift = cc-physical
    assert first_a + second_b == first_b + second_a == ee-cc
    assert first_a - second_a == first_b - second_b == contrast((cc, ce, ec, ee))
    assert left-right == ec-ce
    assert start_shift+left+right+center_shift == endpoint-physical
    return {'endpoint': endpoint, 'product_endpoints': ee, 'first_a': first_a, 'second_a': second_a,
            'first_b': first_b, 'second_b': second_b, 'marginal_a': left, 'marginal_b': right,
            'endpoint_coupling': start_shift, 'center_product': cc, 'physical_center': physical,
            'center_correction': center_shift, 'total': endpoint-physical}


def fourpart(card):
    return tuple(card[x] for x in ('endpoint_coupling','marginal_a','marginal_b','center_correction'))


def stringify(row):
    return {key:str(value) for key,value in row.items()}


def named_witnesses():
    diagonal = joint(SIGNS, SIGNS, (HALF,0,0,HALF))
    represented_center = {(0,0):Q(1)}
    x_squared = finite_partition(lambda x,y: x*x, diagonal, represented_center)
    xy = finite_partition(lambda x,y: x*y, diagonal, represented_center)
    both_squared = finite_partition(lambda x,y: x*x*y*y, diagonal, represented_center)
    assert (x_squared['endpoint'], x_squared['physical_center']) == (xy['endpoint'], xy['physical_center']) == (1,0)
    assert fourpart(x_squared) == (0,1,0,0) and fourpart(xy) == (1,0,0,0)
    assert fourpart(both_squared) == (0,HALF,HALF,0)
    assert tuple(both_squared[key] for key in ('first_a','second_b','second_a','first_b')) == (1,0,0,1)

    bracket = SYMMETRIC_ROUNDING_BRACKET
    same = joint(bracket, bracket, (HALF,0,0,HALF))
    opposite = joint(bracket, bracket, (0,HALF,HALF,0))
    independent_center = joint(bracket, bracket, (Q(1,4),)*4)
    assert marginals(same) == marginals(opposite) == marginals(independent_center)
    assert means(same) == means(opposite) == means(diagonal) == (0,0)
    correction = [finite_partition(lambda x,y:x*y, diagonal, law)['center_correction']
                  for law in (same, opposite, independent_center)]
    assert correction == [-Q(1,4),Q(1,4),0]

    uneven = joint(SIGNS,SIGNS,(Q(1,3),0,0,Q(2,3)))
    center_same = joint((0,1),(0,1),(Q(2,3),0,0,Q(1,3)))
    center_exclusive = joint((0,1),(0,1),(Q(1,3),Q(1,3),Q(1,3),0))
    assert marginals(center_same) == marginals(center_exclusive)
    assert means(uneven) == means(center_same) == means(center_exclusive) == (Q(1,3),Q(1,3))
    uneven_a = finite_partition(lambda x,y:x*y,uneven,center_same)
    uneven_b = finite_partition(lambda x,y:x*y,uneven,center_exclusive)
    assert fourpart(uneven_a) == (Q(8,9),0,0,-Q(2,9))
    assert fourpart(uneven_b) == (Q(8,9),0,0,Q(1,9))

    # Same means, different laws. This product center cannot contribute
    # dependence, yet it differs from a deterministic nominal center.
    spread = independent({-HALF:HALF,HALF:HALF},{0:Q(1)})
    nominal_laws = marginals(represented_center)
    assert means(spread) == means(represented_center) and marginals(spread) != nominal_laws
    mismatch = finite_partition(lambda x,y:x*x, diagonal, spread, nominal_laws)
    assert fourpart(mismatch) == (0,1,0,-Q(1,4))
    return {'x_squared':stringify(x_squared),'xy':stringify(xy),
            'x_squared_y_squared':stringify(both_squared),
            'center_correction_same_opposite_independent':[str(x) for x in correction],
            'uneven_corner_coupling_and_center_same':stringify(uneven_a),
            'uneven_corner_coupling_and_center_exclusive':stringify(uneven_b),
            'matched_means_mismatched_marginal_laws':stringify(mismatch)}


def all_masses(total):
    for a in range(total+1):
        for b in range(total-a+1):
            for c in range(total-a-b+1):
                d = total-a-b-c
                yield tuple(Q(x,total) for x in (a,b,c,d))


def enumerate_laws():
    # Test the richer binary-law identity numerically. Only the aligned
    # equal-half quarter coefficient is part of the sealed Lean file.
    polynomials = (lambda x,y:x*x, lambda x,y:x*y, lambda x,y:x*x*y*y,
                   lambda x,y:x + 3*y, lambda x,y:x*x*y - x*y*y*y + Q(1,7))
    scenarios = list(all_masses(6))
    centers = [joint(SYMMETRIC_ROUNDING_BRACKET,SYMMETRIC_ROUNDING_BRACKET,p) for p in scenarios]
    cases = 0
    for pair in scenarios:
        endpoint = joint(SIGNS,SIGNS,pair)
        p_row_positive, p_col_positive = pair[2]+pair[3], pair[1]+pair[3]
        delta = pair[3] - p_row_positive*p_col_positive
        for function in polynomials:
            gain = delta * contrast(tuple(function(x,y) for x,y in product(SIGNS,repeat=2)))
            for center in centers:
                card = finite_partition(function,endpoint,center)
                assert card['endpoint_coupling'] == gain
                c00,c01,c10,c11 = center.values()
                physical_cov = c11 - (c10+c11)*(c01+c11)
                center_contrast = contrast(tuple(function(x,y) for x,y in center))
                assert card['center_correction'] == -physical_cov*center_contrast
                cases += 1
    return len(scenarios), cases


def enumerate_score_identities():
    count = 0
    for a,b,c,d in product(range(-2,3),repeat=4):
        assert Q(a+d,2)-Q(a+b+c+d,4)==Q(contrast((a,b,c,d)),4)
        for target in (-13,0,Q(1,3)):
            off = (a+d-target)*Q(1,2)
            assert contrast((a,off,off,d))==target
        count += 1
    epsilon = Q(3,7)
    originals = (7,-3,1,2)
    errors = []
    for individual in product((-epsilon,0,epsilon),repeat=4):
        measured = tuple(x+e for x,e in zip(originals,individual,strict=True))
        error = abs(contrast(measured)-contrast(originals))
        assert error <= 4*epsilon
        errors.append(error)
    assert max(errors) == abs(contrast((epsilon,-epsilon,-epsilon,epsilon))) == 4*epsilon
    return count,len(errors),str(epsilon),str(max(errors))


def anchored_rectangles():
    noninteracting = 0
    for entries in product((0,1),repeat=6):
        row = entries[::2]
        second = (0,entries[1]-entries[0])
        additive = all(entries[2*x+y]==row[x]+second[y] for x,y in product(range(3),range(2)))
        anchored_zero = all(contrast((entries[0],entries[y],entries[2*x],entries[2*x+y]))==0
                            for x,y in product(range(3),range(2)))
        assert additive == anchored_zero
        noninteracting += additive
    return 64, noninteracting


if __name__ == '__main__':
    laws,cross = enumerate_laws()
    rectangles,errors,epsilon,sharp = enumerate_score_identities()
    anchor,additive = anchored_rectangles()
    result = {'generated_only':True,'arbitrary_binary_endpoint_and_center_laws_each':laws,
              'exact_joint_law_polynomial_cases':cross,'exact_aligned_corner_tables':rectangles,
              'exact_error_vectors':errors,'corner_error_epsilon':epsilon,'sharp_mixed_error':sharp,
              'anchored_score_tables':anchor,'anchored_additive_score_tables':additive,
              'named_witnesses':named_witnesses()}
    print(json.dumps(result, sort_keys=True, separators=(',',':')))
