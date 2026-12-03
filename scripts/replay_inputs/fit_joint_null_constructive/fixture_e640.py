"""Generated-only E640 exact matrices, finite rounding witness and registered count-scale smoke."""

from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import json

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

import construct_e640 as c
import owner_e640 as owner


def fraction(value):
    return Fraction(float(value))


def raw_product(query, keys, factors):
    left,right=factors
    dense=[[sum((fraction(left[i,w])*fraction(right[w,j]) for w in range(len(right))),Fraction(0))
            for j in range(right.shape[1])] for i in range(len(left))]
    def score(q,k):
        return sum((fraction(q[i])*dense[i][j]*fraction(k[j]) for i in range(len(q)) for j in range(len(k))),Fraction(0))
    return [[tuple(score(q,k) for k in bank) for bank in keys] for q in query]


def exact_truth(query,banks,factors,summary):
    grid=raw_product(query,banks,factors)
    def ordered_variance(row):
        return sum(((a-b)**2 for i,a in enumerate(row) for j,b in enumerate(row) if i!=j),Fraction(0))/(len(row)*(len(row)-1))
    product=sum((ordered_variance(scores) for line in grid for scores in line),Fraction(0))/(len(query)*len(banks))
    joint=sum((ordered_variance(scores[q//2]) for q,scores in enumerate(grid)),Fraction(0))/len(query)
    for key,truth in (('product_rms_moment_enclosure',product),('product_rms_independent_cartesian_enclosure',product),
                      ('product_rms_intersected_enclosure',product),('joint_rms_enclosure',joint)):
        bounds=summary[key]
        assert fraction(bounds['lower'])**2<=truth<=fraction(bounds['upper'])**2
    exact_spread=max(max(line[q//2])-min(line[q//2]) for q,line in enumerate(grid))
    assert exact_spread<=fraction(summary['max_samebank_raw_residual_spread_upper'])
    offbank=max(max(line[b])-min(line[b]) for q,line in enumerate(grid) for b in range(len(banks)) if q//2!=b)
    assert offbank>=Fraction(9,10)*fraction(c.RHO)
    ranks_before=ranks_after=endpoint_unchanged=0
    with localcontext() as ctx:
        ctx.prec=100
        def to_decimal(x):
            return Decimal(x.numerator)/Decimal(x.denominator)
        def probabilities(row):
            values=[ctx.exp(to_decimal((score-max(row))*20)) for score in row]
            return tuple(value/sum(values) for value in values)
        for q,look in enumerate(grid):
            bank=banks[q//2]
            stock=tuple(sum((fraction(x)*fraction(y) for x,y in zip(query[q],key,strict=True)),Fraction(0)) for key in bank)
            edited=tuple(a+b for a,b in zip(stock,look[q//2],strict=True))
            before=sorted(range(len(bank)),key=lambda i:(-stock[i],i))
            after=sorted(range(len(bank)),key=lambda i:(-edited[i],i))
            endpoint_unchanged+=before==after
            for i in range(len(stock)):
                for j in range(i+1,len(stock)):
                    ranks_before+=stock[i]==stock[j]
                    ranks_after+=edited[i]==edited[j]
            p,r=probabilities(stock),probabilities(edited)
            variation=sum(abs(x-y) for x,y in zip(p,r,strict=True))/2
            log_shift=max(abs(ctx.ln(x)-ctx.ln(y)) for x,y in zip(p,r,strict=True))
            assert variation<=Decimal.from_float(summary['softmax_max_total_variation_upper'])
            assert log_shift<=Decimal.from_float(summary['softmax_max_log_probability_shift_upper'])
    counts=summary['fixed_rank_transition_census']
    assert counts['endpoint_full_stable_ranks_unchanged']==endpoint_unchanged and counts['baseline_exact_ties']==ranks_before
    assert ranks_before-counts['broken_ties']+counts['new_ties']==ranks_after


def represented_tie():
    q=np.array([[1,0],[2,0],[0,1],[0,2]],dtype='<f8')
    banks=(np.array([[1,0],[1,2**-22],[2,0]],dtype='<f8'),np.array([[1,0],[1,2],[1,3]],dtype='<f8'))
    left=np.array([[1.],[0.]],dtype='<f8')
    raw=np.array([[0.,1.]],dtype='<f8')
    deadline=monotonic()+60
    proposed=c.factor_projection(q,banks,left,raw,deadline)
    scale=c.SLACK*c.RHO/c.rms_bound(proposed.moment_energy)[1]
    right=raw*scale
    projection=c.factor_projection(q,banks,left,right,deadline)
    report=c.certify(q,banks,left,right,projection,deadline)
    assert report['admitted'] and report['fixed_rank_transition_census']['broken_ties']==2
    assert report['fixed_rank_transition_census']['all_originally_strict_comparisons_preserved']
    exact_truth(q,banks,(left,right),report)
    too_small=right*.25
    new=c.factor_projection(q,banks,left,too_small,deadline)
    result=c.certify(q,banks,left,too_small,new,deadline)
    assert not result['admitted'] and not result['quantitative_gates']['matched_exact_product_rms']
    modified=right.copy(); modified[0,0]=1.
    wrong=c.factor_projection(q,banks,left,modified,deadline)
    bad=c.certify(q,banks,left,modified,wrong,deadline)
    assert not bad['admitted'] and not bad['quantitative_gates']['near_zero_exact_joint_rms']
    return report


def verify_custody(factors, report):
    with TemporaryDirectory(prefix='e640-generated-only-') as folder:
        root=Path(folder).resolve()
        good=root/'positive'
        fail=root/'stop'
        owner.publish(good,{'result':report},factors)
        owner.publish(fail,{'status':'generated-stop'},None)
        aggregate=json.loads((good/'constructive-null.safe.json').read_bytes())
        assert aggregate['private_factor_archive']['sha256']==owner.digest((good/'factors.private.npz').read_bytes())
        assert (good/'factors.private.npz').stat().st_mode&0o777==0o600
        assert {x.name for x in fail.iterdir()}=={'constructive-null.safe.json'}
        assert json.loads((fail/'constructive-null.safe.json').read_bytes())['private_factor_archive'] is None


def generated(exact_size=False):
    rng=np.random.Generator(np.random.PCG64(640711 if exact_size else 640700))
    sizes=(57,)*42+(56,)*147+(26,)*18+(25,)*28 if exact_size else (10,9,8,3,2)
    dim=384 if exact_size else 8
    rank=6 if exact_size else 2
    q=(rng.standard_normal((2*len(sizes),dim))*.05).astype('<f4').astype('<f8')
    banks=tuple((rng.standard_normal((m,dim))*.05).astype('<f4').astype('<f8') for m in sizes)
    answer,status=c.constructive_replay(q,banks,monotonic()+c.WALL,rank=rank)
    assert answer is not None and all(status['quantitative_gates'].values())
    assert status['fixed_rank_transition_census']['strict_reversals']==0
    if not exact_size:
        exact_truth(q,banks,answer,status)
        verify_custody(answer,status)
    else:
        assert status['dimension_certificate']=={'rank_upper':6,'annihilator_endpoints':378,'remaining_endpoints':92,
            'explicit_constraint_rows':2244,'coefficient_columns':2304,'theorem_kernel_lower_bound_in_fixed_left_family':60}
        assert status['endpoint_occurrences']==470 and status['complete_bank_rows']==11794
    return status


def main():
    with threadpool_limits(limits=2):
        assert all(0<x['num_threads']<=2 for x in threadpool_info())
        tie=represented_tie()
        small=generated()
        big=generated(exact_size=True)
    strip=lambda report: {key:report[key] for key in ('dimension_certificate','fit_components','endpoint_occurrences',
        'complete_bank_rows','stored_factor_shapes','quantitative_gates','offbank_certified_effect_bin')}
    print(owner.wire({'generated_only':True,'old_fit_or_any_native_rows_opened':False,
                      'scalar_fraction_and_decimal_oracles_replayed':True,'wrong_scale_and_nonnull_controls_stopped':True,
                      'exact_tie_dissolutions_in_separate_near_null_fixture':tie['fixed_rank_transition_census']['broken_ties'],
                      'small_fixture':strip(small),'generated_native_shape_fixture':strip(big),
                      'source_only_private_factor_custody_fixture_verified':True}).decode(),end='')


if __name__=='__main__':
    main()
