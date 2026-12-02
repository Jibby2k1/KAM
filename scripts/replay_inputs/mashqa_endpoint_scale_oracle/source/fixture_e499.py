"""Independent exact rational feasibility and reproduced owner-aggregate fixture."""
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import endpoint_e499 as e
import owner_e499 as owner


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('invalid E499 stage accepted')


def replay(s,parts,r):
    a,b=s
    x=[r*F(float(v)) for v in a]
    y=[F(float(v)) for v in b]
    mid=[(u+v)/2 for u,v in zip(x,y,strict=True)]
    a2=[u-v for u,v in zip(x,mid,strict=True)]
    b2=[u-v for u,v in zip(y,mid,strict=True)]
    return all(a2[i]>a2[j] and b2[i]<b2[j] for i,j in parts)


def check_envelope(cases,l,h):
    ts={l,h}
    for seq in cases.values():
        for (a,b),p in seq:
            for i,j in p:
                dx=F(float(a[i]))-F(float(a[j]))
                dy=F(float(b[j]))-F(float(b[i]))
                if dx and l<=-dy/dx<=h:
                    ts.add(-dy/dx)
    q=sorted(ts)
    q+= [(x+y)/2 for x,y in zip(q[:-1],q[1:],strict=True)]
    totals=([],[],[])
    direct={}
    for method,seq in cases.items():
        v=[[replay(k,p,r) for k,p in seq] for r in q]
        direct[method]=v
    for a,b in zip(direct['true'],direct['conditional'],strict=True):
        totals[0].append(sum(a))
        totals[1].append(sum(b))
        totals[2].append(sum(b)-sum(a))
    return {k:[min(j),max(j)] for k,j in zip(('true','conditional','conditional_minus_true'),totals,strict=True)}


def rows():
    rng=np.random.Generator(np.random.PCG64(499091))
    off=np.arange(0,73,9,dtype=np.int64)
    pairs=[(0,5),(2,7),(4,1),(6,3)]
    basis=[({0},{1}),({0},{1}),({0,1,2},{2,3}),({0,3,4},{1,2,4})]
    supports=[None]*8
    base=rng.integers(-12,13,size=(5,72)).astype(np.float64)/8
    c=base.copy()
    levels=(([-1.,0.],[-1.,0.]),([1.,0.],[1.,0.]))
    for i,((x,y),(a,b)) in enumerate(zip(pairs,basis,strict=True)):
        supports[x],supports[y]=a,b
        l,r=slice(*off[x:x+2]),slice(*off[y:y+2])
        if i<2:
            for j in range(5):
                base[j,l][:2]=levels[i][0]
                base[j,r][:2]=levels[i][1]
        bias=rng.integers(-8,9,size=(5,9)).astype(np.float64)/8
        c[:,l]=base[:,l]-bias
        c[:,r]=base[:,r]-bias
    order=lambda a:np.concatenate([np.argsort(-a[:,l:r],axis=-1,kind='stable').astype(np.int32)
                                  for l,r in zip(off[:-1],off[1:],strict=True)],axis=1)
    paired=SimpleNamespace(pairs=pairs,support=supports,offsets=off)
    num=(base,order(base),c,order(c))
    return num,paired,order


def run(e484_path,e471_path):
    owner.manifest(e484_path/'E484_STAGE.sha256',owner.E484_STAGE)
    sys.path.insert(0,str(e484_path))
    import owner_e484 as old
    prior=old.verified_parent(e471_path)
    old.stage(owner.E484_STAGE,prior)
    import metrics_e471 as m471
    from transition_e484 import summary
    num,p,rank_order=rows()
    profiles=e.from_arrays(*num,p,5)
    base,br,c,cr=num
    methods=('true','global','conditional','donor')
    labels=[{'arm':m,'seed':seed} for m in methods for seed in prior.SEEDS]
    y,r=np.concatenate((base,base,c,base)),np.concatenate((br,br,cr,br))
    legacy=summary(y,r,p,prior.SEEDS,{(z['arm'],z['seed']):i for i,z in enumerate(labels)})
    measures,_=m471.score_vectors(y,r,p)
    points=measures['strict_exclusive'].mean(axis=1)
    g={'exact_direction_audit':m471.exact_direction_audit(y,labels,p),
       'strata':{'all_components':{'means':{'true':{'strict_exclusive':float(points[:5].mean())},
                                                       'conditional':{'strict_exclusive':float(points[10:15].mean())}}}}}
    e.compare_legacy(profiles,g,legacy,5)
    broken=c.copy()
    broken[0,0]=np.nextafter(broken[0,0],np.inf)
    reject(lambda:e.from_arrays(base,br,broken,rank_order(broken),p,5))
    cases={k:[] for k in e.METHODS}
    flip={k:[] for k in e.METHODS}
    for one,two in p.pairs:
        left,right=slice(*p.offsets[one:one+2]),slice(*p.offsets[two:two+2])
        a,b=p.support[one],p.support[two]
        req=tuple(product(sorted(a-b),sorted(b-a)))
        for method,z in zip(e.METHODS,(base,c),strict=True):
            for seed in range(5):
                cases[method].append(((z[seed,left],z[seed,right]),req))
                flip[method].append(((z[seed,right],z[seed,left]),tuple((j,i) for i,j in req)))
    scoped=e.summarize(profiles,np.ones(4,bool),5)
    for name,(l,h) in e.BANDS.items():
        stats=scoped['bands'][name]['same_ratio_extrema']
        direct=check_envelope(cases,l,h)
        assert direct==check_envelope(flip,l,h)
        assert {k:[stats[k][g]['component_seed_count'] for g in ('minimum','maximum')] for k in stats}==direct
    equal=[e.interval([(-1,1)]),e.interval([(1,-1)])]
    touch=e.sweep({'true':equal,'conditional':equal},F(1,2),F(2))
    assert touch['same_ratio_extrema']['true']['minimum']['component_seed_count']==0
    assert touch['same_ratio_extrema']['true']['maximum']['component_seed_count']==1
    assert touch['distinct_tested_boundary_or_open_interval_states']==5
    probe=SimpleNamespace(owner_keys=lambda *a:None)
    with patch.object(owner,'source',return_value=(object(),probe)), \
         patch.object(owner,'receipt_auth',return_value=(None,None)), \
         patch.object(owner,'bind_blind',side_effect=ValueError('bad score seal')), \
         patch.object(probe,'owner_keys') as keys:
        reject(lambda:owner.execute(None))
        assert not keys.called
    return {'study':owner.STUDY,'protocol_sha256':owner.PROTOCOL,'generated_only':True,
            'fake_components':4,'fake_frozen_seeds':5,'exact_parent_e471_and_e484_metrics_replayed':True,
            'exact_two_arm_ratio_one_difference_vector_required':True,'one_ulp_field_drift_rejected':True,
            'both_positive_band_extrema_match_independent_Fraction_midpoint_oracle':True,
            'closed_bands_global_endpoint_reciprocity_verified':True,'coincident_cutoff_point_preserved':True,
            'full_rank_authentication_before_labels_checked':True,'native_scores_or_labels_opened':False}


if __name__=='__main__':
    print(json.dumps(run(*(Path(z).resolve() for z in sys.argv[1:])),sort_keys=True,separators=(',',':')))
