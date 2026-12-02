"""Exhaust exact finite laws and test shared orientation with simulated outcomes."""
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from math import comb, isclose

from audit_e260 import hash_assignment, old_assignment
from orientation_law import assess, correctness_counts, fixed_law, independent_law, select, shared_moments


def exact_brute():
    fixtures = 0
    laws = 0
    persons = 0
    for n in range(1, 6):
        pairs = tuple(product((0, 1), repeat=2))
        hands = list(product((0, 1), repeat=n))
        for rows in product(pairs, repeat=n):
            f, m = map(tuple, zip(*rows))
            counts = correctness_counts(f, m)
            indep, denominator = independent_law(counts)
            explicit = Counter(select(f, m, a) for a in hands)
            assert set(indep) == set(explicit) and all(indep[k] * (1<<n) == explicit[k] * denominator for k in indep)
            for count in range(n+1):
                conditional, total = fixed_law(counts, count)
                brute = Counter(select(f, m, a) for a in hands if sum(a) == count)
                assert conditional == brute and sum(brute.values()) == total == comb(n,count)
                laws += 1
            persons += len(hands)
            fixtures += 1
    return fixtures,laws,persons


def shared_check():
    f = [(1,0,1,0), (0,1,0,1), (1,1,0,0)]
    m = [(0,1,1,1), (0,0,1,0), (1,0,0,0)]
    pool = [(1,1,1,0), (0,0,0,1), (0,1,0,1)]
    orientations = {'e209_exact_balance': (0,0,1,1),'e248_opaque_hash':(0,1,1,1)}
    counts = shared_moments(list(zip(f,m,pool)),orientations,2)
    for quota, field in [(2,'fixed_balanced_shared_assignment_moments'),(3,'fixed_opaque_mirror_count_shared_assignment_moments'),(None,None)]:
        choices = [a for a in product((0,1),repeat=4) if quota is None or sum(a)==quota]
        points = [Fraction(sum(select(x,y,choice) for x,y in zip(f,m)),12) for choice in choices]
        mean = sum(points,Fraction())/len(points)
        variance = sum((x-mean)**2 for x in points)/len(points)
        measured = (counts[field]['variance_accuracy'] if field else counts['independent_fair_shared_assignment_variance_accuracy'])
        means = (counts[field]['expected_accuracy'] if field else counts['fair_expected_accuracy'])
        assert isclose(float(variance),measured,abs_tol=1e-17) and isclose(float(mean),means,abs_tol=1e-17)
    for key, v in orientations.items():
        assert counts['realized_assignments'][key]['accuracy_equal_arm'] == sum(select(x,y,v) for x,y in zip(f,m))/12


def fixed_controls():
    mock_ids = ('test-case-f0','test-case-f1','test-case-f2','test-case-f3')
    a = old_assignment(mock_ids,'opaque-edge')
    assert sum(a)==2 and a==old_assignment(mock_ids,'opaque-edge') and a[::-1]==old_assignment(mock_ids[::-1],'opaque-edge')
    b = hash_assignment(4,'opaque-edge')
    assert b == hash_assignment(4,'opaque-edge')
    asg = {'e209_exact_balance':a,'e248_opaque_hash':b}
    direct = assess((0,0,1,1),(1,0,0,1), (0,0,1,1), asg, 2)
    assert direct['fair_expected_minus_pool_accuracy']==0 and direct['potential_correctness']=={
        'both_correct':1,'forward_only_correct':1,'mirror_only_correct':1,'neither_correct':1}
    for val in (0,1):
        fixed=(val,)*4
        atom=assess(fixed,fixed,fixed,asg,2)
        for law in atom['exact_orientation_laws'].values():
            assert law['central_95_discrete_correct_count']==[4*val]*2 and law['sd_accuracy']==0
            assert law['strict_point_margin_around_pool_probability']==1
            assert all(t=={'p_at_or_below':1.,'p_at_or_above':1.,'p_exact_tie':1.} for t in law['observed_inclusive_tails'].values())
    comparator=[0]*20
    forward=(1,)+(0,)*19
    asg20={'e209_exact_balance':(0,)*10+(1,)*10,'e248_opaque_hash':(0,)*20}
    band=assess(forward,forward,comparator,asg20,10)
    assert all(law['strict_point_margin_around_pool_probability']==0 for law in band['exact_orientation_laws'].values())
    offset = 1.0
    truth=(1.,-1.,1.,-1.)
    fm=((1.,1.),(1.,1.),(2.,-1.),(-2.,2.))
    corrected_f = tuple(int(y*(x-offset)>0) for y,(x,z) in zip(truth,fm))
    corrected_m = tuple(int(-y*(z-offset)>0) for y,(x,z) in zip(truth,fm))
    tie_fixture = assess(corrected_f,corrected_m,tuple(int(y*(x-z)>0) for y,(x,z) in zip(truth,fm)),asg,2)
    assert tie_fixture['potential_correctness']['neither_correct']==2


if __name__ == '__main__':
    rows,laws,persons=exact_brute()
    shared_check()
    fixed_controls()
    result={'status':'pass','generated_only':True,'binary_potential_outcome_arrays_exhausted':rows,
            'fixed_quota_laws_checked':laws,'assignment_vectors_exhausted':persons,
            'shared_scalar_exact_variance_checked':True,'ties_zero_variance_and_exact_band_boundary_checked':True,
            'replayed_hash_kinds_generated_only':2,'native_scores_or_source_roles_opened':0}
    print(json.dumps(result,sort_keys=True,separators=(',',':')))
