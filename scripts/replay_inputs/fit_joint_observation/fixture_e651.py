"""Independent exact row oracle and full registered aggregate-shape check."""

from argparse import ArgumentParser
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
import json

import numpy as np
from scipy import linalg
from threadpoolctl import threadpool_info, threadpool_limits

import observe_e651 as e
import interval_e620 as iv


def fraction(x):
    return F(float(x))


def dot(a,b):
    return sum((x*y for x,y in zip(a,b,strict=True)),F(0))


def oracle(query,keys,chart,rows):
    left = tuple(tuple(map(fraction,row)) for row in chart.left.T)
    r,d,s = chart.coefficients.shape
    right = tuple(tuple(tuple(map(fraction,row)) for row in chart.coefficients[:,:,col]) for col in range(s))
    out = []
    for qi,a,k in zip(rows.query,rows.anchor,rows.slot,strict=True):
        q = tuple(map(fraction,query[qi]))
        kdelta = tuple(fraction(x)-fraction(y) for x,y in zip(keys[k],keys[a],strict=True))
        assert len(q) == len(kdelta) == d and all(len(x) == r for x in right)
        ql = tuple(dot(q,u) for u in left)
        out.append(tuple(dot(ql,tuple(dot(m,kdelta) for m in C)) for C in right))
    return tuple(out)


def enclose(block,truth):
    assert all(fraction(lo)<=value<=fraction(hi) for line,a,b in zip(truth,*block,strict=True)
               for lo,value,hi in zip(a,line,b,strict=True))


def exact_det(matrix):
    if len(matrix) == 1:
        return matrix[0][0]
    return sum((-1)**i*entry*exact_det(tuple(row[:i]+row[i+1:] for row in matrix[1:]))
               for i,entry in enumerate(matrix[0]))


def small_fixture():
    gen = np.random.Generator(np.random.PCG64(651701))
    sizes,d,rank,width = (10,9,8,3,2),8,2,4
    q = gen.normal(0,.05,(2*len(sizes),d)).astype('<f4').astype('<f8')
    banks = tuple(gen.normal(0,.05,(n,d)).astype('<f4').astype('<f8') for n in sizes)
    deadline = monotonic()+60
    chart = e.proposal_chart(q,banks,rank,width,deadline)
    offsets = np.concatenate(([0],np.cumsum(sizes)))
    cross = e.complete_rows(offsets,e.whole_bank_cycle(len(banks)))
    own = e.complete_rows(offsets,np.arange(len(banks)))
    keys = np.concatenate(banks,axis=0)
    exact_chart = e.ExactChart(q,keys,chart,deadline)
    true_cross = oracle(q,keys,chart,cross)
    true_own = oracle(q,keys,chart,own)
    enclose(exact_chart.bounds(cross),true_cross)
    enclose(exact_chart.bounds(own),true_own)
    own_bound = e.own_bank_upper(exact_chart,own,deadline)
    assert max(abs(t) for row in true_own for t in row) <= fraction(own_bound['maximum_absolute_entry_upper'])
    assert sum(t*t for row in true_own for t in row) <= fraction(own_bound['original_operator_frobenius_upper'])**2
    nominal = e.nominal_rows(q,keys,chart,cross,deadline)
    _,_,indices = linalg.qr(nominal.T,mode='economic',pivoting=True)
    take = indices[:width]
    design = nominal[take]
    rows = cross.select(take)
    oracle_t = tuple(true_cross[i] for i in take)
    assert exact_det(oracle_t) != 0
    inv = np.linalg.solve(design,np.eye(width))
    result = e.inverse_certificate(design,exact_chart.bounds(rows),proposed=inv)
    assert result['certificate_pass']
    residual = []
    for i, row in enumerate(inv):
        for j,t in enumerate(zip(*oracle_t,strict=True)):
            residual.append(F(i==j)-dot(tuple(map(fraction,row)),t))
    assert sum(t*t for t in residual) <= fraction(result['inverse_residual_frobenius_upper'])**2
    assert sum(fraction(t)**2 for t in inv.flat) <= fraction(result['inverse_frobenius_upper'])**2
    gain = fraction(result['frame_gain_lower'])
    for x in ((F(1),F(0),F(0),F(0)), (F(-6),F(2),F(-9),F(8))):
        assert gain**2*dot(x,x) <= sum(dot(row,x)**2 for row in oracle_t)
    status = e._scan(q,banks,deadline,rank,width,native=False)
    assert status['minimum_new_scalars_for_selected_gain_certified'] == width
    return {'exact_chart_rows_checked':len(cross)+len(own),'independent_exact_det_nonzero':True,
            'exact_inverse_residual_enclosed':True,'exact_squared_frame_probes_checked':2,
            'sufficient_new_observations_on_generated_chart':width}


def failure_fixtures():
    identity = np.eye(2,dtype='<f8')
    singular = np.array([[1.0,0.0],[0.0,0.0]],dtype='<f8')
    answer = e.inverse_certificate(identity,iv.point(singular))
    assert not answer['certificate_pass'] and answer['inverse_residual_frobenius_upper'] >= 1
    assert not e.inverse_certificate(identity,iv.point(identity),proposed=np.zeros_like(identity))['certificate_pass']
    assert e.inverse_certificate(singular,iv.point(singular))['status'] == 'inverse-proposal-singular-or-failed'
    return {'false_nominal_invertibility_refused':True,'bad_proposed_inverse_refused':True,
            'singular_nominal_proposal_classified_as_inconclusive':True}


def full_fixture():
    # Same public invented count profile as E640's shape canary, independently
    # generated values and an explicit duplicate anchor occurrence census.
    sizes = (57,)*42+(56,)*147+(26,)*18+(25,)*28
    rng = np.random.Generator(np.random.PCG64(651784))
    q = (rng.standard_normal((470,384))*.05).astype('<f4').astype('<f8')
    banks = tuple((rng.standard_normal((m,384))*.05).astype('<f4').astype('<f8') for m in sizes)
    for b in banks[::17]:
        b[1] = b[0]
    report = e.investigate(q,banks,monotonic()+e.WALL)
    assert report['selected_cross_chart_injective'] and report['minimum_new_scalars_for_selected_gain_certified'] == 60
    assert report['complete_cross_census']['cross_identical_anchor_key_zero_rows'] == 28
    selected = report['fixed_same_size_observation_subsets']['pivoted_qr']
    spread = report['fixed_same_size_observation_subsets']['canonical_spread']
    assert selected['inverse_residual_frobenius_upper'] < 1 and selected['frame_gain_lower'] > 0
    aggregate = {'dimensions':report['dimension_certificate'],'cross_rows':23118,'exact_known_zero_cross_rows':28,
                 'selected_injective':True,'same_size_canonical_control_certified':spread['certificate_pass'],
                 'new_scalar_count_needed_to_attain_selected_gain':60}
    return aggregate, report


def main():
    args = ArgumentParser(description=__doc__)
    args.add_argument('--full-generated-aggregate',type=Path)
    args = args.parse_args()
    with threadpool_limits(limits=2):
        assert all(0<x['num_threads']<=2 for x in threadpool_info())
        oracle_checks = small_fixture()
        negative = failure_fixtures()
        full,actual = full_fixture()
    if args.full_generated_aggregate:
        with args.full_generated_aggregate.open('x') as file:
            json.dump(actual | {'generated_only':True},file,sort_keys=True,separators=(',',':'),allow_nan=False)
            file.write('\n')
    print(json.dumps({'generated_only':True,'exact_oracle':oracle_checks,'negative_controls':negative,
                      'new_generated_full_shape':full},sort_keys=True,separators=(',',':'),allow_nan=False))


if __name__ == '__main__':
    main()
