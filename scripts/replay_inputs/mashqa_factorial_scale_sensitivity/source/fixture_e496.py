"""Independent Fraction reconstruction of full fixed-cohort cutoff states."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import owner_e496 as owner
import scale_e496 as e


def reject(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError('invalid E496 sample accepted')


def independent_vectors(x):
    a,b,c,d=(tuple(F(float(s)) for s in row) for row in x)
    plus=lambda p,q:tuple((z+w)/2 for z,w in zip(p,q,strict=True))
    minus=lambda p,q:tuple((z-w)/2 for z,w in zip(p,q,strict=True))
    return (plus(a,b),plus(c,d)),(minus(a,b),minus(c,d))


def strict_at(score,requests,r):
    c,d=independent_vectors(score)
    cg=(c[0],tuple(r*x for x in c[1]))
    dg=(d[0],tuple(r*x for x in d[1]))
    states=[]
    for direction,center in product(dg,cg):
        f=tuple(x+y for x,y in zip(center,direction,strict=True))
        b=tuple(x-y for x,y in zip(center,direction,strict=True))
        states.append(int(all(f[l]>f[r] and b[l]<b[r] for l,r in requests)))
    for raw in score[2:]:
        p=tuple(F(float(z)) for z in raw)
        q=tuple(r*z for z in p)
        sort=lambda values:sorted(range(len(values)),key=lambda k:(-values[k],k))
        assert sort(p)==sort(q)
        assert all((p[i]==p[j])==(q[i]==q[j]) for i,j in product(range(len(p)),repeat=2))
    return states


def knots(x,requests):
    c,d=independent_vectors(x)
    both=[]
    for i,j in requests:
        c0,c1=abs(c[0][i]-c[0][j]),abs(c[1][i]-c[1][j])
        d0,d1=d[0][i]-d[0][j],d[1][i]-d[1][j]
        if c1:
            both.append(d0/c1)
        if d1:
            both.append(c0/d1)
    return both


def factorial_rates(states):
    o,c,d,n=states
    return F(c-o+n-d,2),F(d-o+n-c,2),o+n-c-d


def independent_ranges(cases,lo,hi):
    points=sorted({lo,hi}|{r for s,p in cases for r in knots(s,p) if lo<=r<=hi})
    tested=sorted(points+[(l+r)/2 for l,r in zip(points[:-1],points[1:],strict=True)])
    array=[]
    robust=[Counter(),Counter()]
    for t in tested:
        each=[strict_at(s,p,t) for s,p in cases]
        totals=[sum(v) for v in zip(*each,strict=True)]
        array.append(factorial_rates(totals))
    for x,p in cases:
        v=[factorial_rates(strict_at(x,p,t)) for t in tested]
        for k in range(2):
            a,b=min(y[k] for y in v),max(y[k] for y in v)
            robust[k]['positive' if a>0 else 'negative' if b<0 else 'zero' if a==b==0 else 'unresolved']+=1
    return ([[str(F(min(v[k] for v in array),len(cases))),str(F(max(v[k] for v in array),len(cases)))] for k in range(3)],
            robust)


def panel(m):
    rng=np.random.Generator(np.random.PCG64(496093))
    pairs=[(0,7),(5,2),(1,6),(3,4)]
    shapes=[8]*8
    offset=np.r_[0,np.cumsum(shapes,dtype=np.int64)]
    support=[None]*8
    for (a,b),(p,q) in zip(pairs,[({0},{1}),({0,1,2},{1,3}),({0,1,2,3},{4,5,6}),({0},{1})],strict=True):
        support[a],support[b]=p,q
    x=rng.integers(-12,14,size=(15,int(offset[-1]))).astype(float)/8
    x[0,:2]=[2,0]
    x[0,offset[7]:offset[7]+2]=[0,0]
    x[5,:2]=[2,0]
    x[5,offset[7]:offset[7]+2]=[0,0]
    x[10,:2]=[2.5,0]
    x[10,offset[7]:offset[7]+2]=[-1.5,0]
    ranks=np.concatenate([np.argsort(-x[:,s:t],axis=-1,kind='stable').astype(np.int32)
                          for s,t in zip(offset[:-1],offset[1:],strict=True)],axis=1)
    paired=SimpleNamespace(pairs=pairs,support=support,offsets=offset)
    output,sign=m.panel(x,ranks,paired,5)
    prof=e.make_profiles(x,paired,output,m,5)
    cases={arm:[] for arm in e.ARMS}
    for a,b in pairs:
        l,r=slice(*offset[a:a+2]),slice(*offset[b:b+2])
        comparisons=tuple(product(sorted(support[a]-support[b]),sorted(support[b]-support[a])))
        for seed in range(5):
            for idx,arm in enumerate(e.ARMS):
                counter=(idx+1)*5+seed
                cases[arm].append(((x[seed,l],x[seed,r],x[counter,l],x[counter,r]),comparisons))
    return output,sign,prof,cases


def run(source):
    assert owner.manifest(source/'E491_STAGE.sha256',owner.E491_STAGE)['factorial_e491.py']
    sys.path.insert(0,str(source))
    import factorial_e491 as m
    output,sign,prof,cases=panel(m)
    scopes={'all_components':np.ones(4,bool),'shared_unequal_informative':np.array([False,True,False,False]),
            'other':np.array([True,False,True,True]),'union_at_most_5':np.array([True,True,False,True]),
            'union_above_5':np.array([False,False,True,False]),'both_endpoints_individually_fit_at_5':np.ones(4,bool),
            'some_endpoint_above_5':np.zeros(4,bool)}
    published={name:m.summarize(output,sign,mask,draws=16) for name,mask in scopes.items()}
    got=e.summaries(prof,output,published,scopes,m.METRICS,5)
    assert got['some_endpoint_above_5']['arms'] is None
    assert got['all_components']['arms']['balanced']['wide']['singleton_exclusive_comparison_components']==2
    for arm in e.ARMS:
        for name,(l,u) in e.RANGES.items():
            report=got['all_components']['arms'][arm][name]
            expected,counts=independent_ranges(cases[arm],l,u)
            for idx,v in enumerate(('center','direction','interaction')):
                r=report[v]
                assert [r[k]['exact_fraction'] for k in ('minimum','maximum')]==expected[idx]
                if idx<2:
                    assert Counter(r['component_seed_robust_sign_counts'])==counts[idx]
    fields=published['all_components']['arms']['balanced']['cell_per_seed']['ordinary']
    fields['strict_exclusive'][0]+=1e-8
    reject(lambda:e.summaries(prof,output,published,scopes,m.METRICS,5))
    profiles=[e.Trial(False,False,F(1),F(1),True)]
    hole=e.sweep(profiles,F(1,2),F(2),1)
    assert hole['coincident_center_and_direction_interior_cutoffs']==1
    assert hole['interaction']['minimum']['exact_fraction']=='-1' and hole['interaction']['maximum']['exact_fraction']=='0'
    assert hole['interaction']['maximum_attained_in_state_types']==['exact_interior_cutoff']
    reject(lambda:e.sweep([e.Trial(True,True,F(1,2),F(2),True)],F(1,3),F(3),1))
    probe=SimpleNamespace(prior=SimpleNamespace(owner_keys=lambda *args:None))
    with patch.object(owner,'load',return_value=(None,None,probe,None)), \
         patch.object(owner,'grade_receipts'), \
         patch.object(probe,'trial',create=True), \
         patch.object(probe,'blind_inputs',side_effect=ValueError('bad blind rank'),create=True), \
         patch.object(probe.prior,'owner_keys') as held:
        probe.trial.return_value=(None,None,None)
        reject(lambda:owner.execute(None))
        assert not held.called
    return {'study':owner.STUDY,'protocol_sha256':owner.PROTOCOL,'generated_only':True,'source_e491_stage_sha256':owner.E491_STAGE,
            'exact_r1_all_metrics_and_patterns_both_arms_fixed_masks':True,'mismatched_original_per_seed_metrics_rejected':True,
            'both_intervals_all_three_effects_reproduced_by_independent_Fraction_scores':True,
            'singleton_counts_and_invalid_singleton_obstruction_verified':True,'coincident_cutoff_retained_as_distinct_state':True,
            'native_score_rank_and_tie_checks_verified_for_positive_scaling':True,
            'gold_loader_closed_on_bad_blind_inputs':True,'native_data_or_results_opened':False}


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]).resolve()),sort_keys=True,separators=(',',':')))
