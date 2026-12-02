"""Exact positive relative-scale cutoffs and count sweep for fixed E491 paired fields."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product

import numpy as np


CELLS=('ordinary','center_only','direction_only','both')
ARMS=('balanced','swap')
RANGES={'near_native':(F(9,10),F(11,10)), 'wide':(F(1,2),F(2))}


def check(test,why):
    if not test:
        raise ValueError('e496-'+why)


@dataclass(frozen=True)
class Trial:
    ordinary: bool
    counter: bool
    center_upper: F | None
    direction_lower: F | None
    singleton: bool

    def cells(self,r):
        return (self.ordinary,self.center_upper is None or r<self.center_upper,
                self.direction_lower is not None and self.direction_lower<r,self.counter)


def better(a,b,minimize):
    if b is None:
        return a
    left,right=a[0]*b[1],b[0]*a[1]
    return a if (left<right if minimize else left>right) else b


def frame(centers,directions,comparisons):
    """The E491 integer fields share a factor, which cancels from every cutoff."""
    c0,c1=centers
    d0,d1=directions
    upper=lower=None
    bad_center,bad_direction=False,False
    for x,y in comparisons:
        g0,g1=d0[x]-d0[y],d1[x]-d1[y]
        h0,h1=abs(c0[x]-c0[y]),abs(c1[x]-c1[y])
        bad_center|=g0<=0
        bad_direction|=g1<=0
        if g0>0 and h1>0:
            upper=better((g0,h1),upper,True)
        if g1>0:
            lower=better((h0,g1),lower,False)
    # C upper 0 denotes impossible; C upper None denotes no upper constraint.
    # D lower None denotes impossible; D lower 0 denotes no positive restriction.
    uc=F(0) if bad_center else F(*upper) if upper is not None else None
    ld=None if bad_direction else F(*lower) if lower is not None else F(0)
    return uc,ld


def make_profiles(values,paired,raw,e491,seed_count):
    m=len(paired.pairs)
    check(raw.shape==(2,4,len(e491.METRICS),seed_count,m),'exact-inherited-panel-shape')
    result={arm:[] for arm in ARMS}
    for i,(l,r) in enumerate(paired.pairs):
        s,t=slice(*paired.offsets[l:l+2]),slice(*paired.offsets[r:r+2])
        x,y=paired.support[l],paired.support[r]
        comparisons=tuple(product(sorted(x-y),sorted(y-x)))
        check(bool(comparisons),'same-complete-exclusive-comparisons')
        for seed in range(seed_count):
            for a,arm in enumerate(ARMS):
                z=(a+1)*seed_count+seed
                vec=(values[seed,s],values[seed,t],values[z,s],values[z,t])
                center,direction=e491.exact_fields(vec)
                u,low=frame(center,direction,comparisons)
                q=raw[a,:,0,seed,i]
                xpair=Trial(bool(q[0]),bool(q[3]),u,low,len(comparisons)==1)
                check(xpair.cells(F(1))==tuple(q.astype(bool)),'native-unit-individual-strict-cell-parity')
                result[arm].append(xpair)
    return result


def interaction_sum(counts):
    a,c,d,b=counts
    return a+b-c-d


def contribution_numerators(counts):
    a,c,d,b=counts
    first=(c-a)+(b-d)
    second=(d-a)+(b-c)
    check(first+second==2*(b-a),'exact-two-path-algebra')
    return first,second


def singleton_check(profile,lo,hi):
    knots=sorted({lo,hi}|{x for x in (profile.center_upper,profile.direction_lower) if x is not None and lo<=x<=hi})
    inner=[(a+b)/2 for a,b in zip(knots[:-1],knots[1:],strict=True)]
    check(all(abs(interaction_sum(profile.cells(r)))<=1 for r in knots+inner),'e490-single-exclusive-comparison-bound')


def parts(n):
    return {'exact_fraction':str(n),'percentage_points':100*float(n)}


def sign(lo,hi):
    return ('positive' if lo>0 else 'negative' if hi<0 else 'zero' if lo==hi==0 else 'unresolved')


def sweep(profiles,lo,hi,seed_count):
    n=len(profiles)
    check(n>0 and n%seed_count==0 and 0<lo<=hi,'closed-positive-interval-complete-trial-count')
    cuts_c,cuts_d=Counter(),Counter()
    first=np.zeros(4,dtype=np.int64)
    last=first.copy()
    per=[Counter(),Counter()]
    singleton=0
    blocked_center=blocked_direction=0
    for q in profiles:
        singleton+=int(q.singleton)
        if q.singleton:
            singleton_check(q,lo,hi)
        left,right=q.cells(lo),q.cells(hi)
        first+=left
        last+=right
        ml=contribution_numerators(left)
        mr=contribution_numerators(right)
        check(mr[0]<=ml[0] and ml[1]<=mr[1],'e494-individual-endpoint-monotonicity')
        per[0][sign(mr[0],ml[0])]+=1
        per[1][sign(ml[1],mr[1])]+=1
        a,b=q.center_upper,q.direction_lower
        blocked_center+=int(a==0)
        blocked_direction+=int(b is None)
        if a is not None and lo<a<=hi:
            cuts_c[a]+=1
        if b is not None and lo<=b<hi:
            cuts_d[b]+=1
    check(singleton%seed_count==0,'singleton-count-fixed-across-seeds')
    check(all(sum(t.values())==n for t in per),'complete-robust-sign-partitions')
    knots=sorted({lo,hi}|set(cuts_c)|set(cuts_d))
    deepest=biggest=None
    low_kinds,high_kinds=set(),set()
    s=first.copy()
    bounds=2*n-singleton
    nstates=0
    def inspect(representative):
        nonlocal deepest,biggest,nstates
        nstates+=1
        value=interaction_sum(s)
        check(abs(value)<=bounds,'e490-exact-cohort-singleton-tightened-bound')
        if deepest is None or value<deepest:
            deepest=value
            low_kinds.clear()
        if biggest is None or value>biggest:
            biggest=value
            high_kinds.clear()
        if value==deepest:
            low_kinds.add(representative)
        if value==biggest:
            high_kinds.add(representative)
    for x in knots:
        s[1]-=cuts_c[x]
        inspect('closed_endpoint' if x in {lo,hi} else 'exact_interior_cutoff')
        if x<hi:
            s[2]+=cuts_d[x]
            inspect('open_segment')
    check(np.array_equal(s,last),'sweep-count-recomputed-at-final-endpoint')
    h1=contribution_numerators(first)
    h2=contribution_numerators(last)
    check(h2[0]<=h1[0] and h1[1]<=h2[1],'e494-cohort-endpoint-monotonicity')
    names=('positive','negative','zero','unresolved')
    values=[(h2[0],h1[0]),(h1[1],h2[1])]
    methods={method:{'minimum':parts(F(int(low),2*n)),'maximum':parts(F(int(high),2*n)),
                     'cohort_robust_sign':sign(low,high),'component_seed_robust_sign_counts':{k:cnt[k] for k in names}}
                  for method,(low,high),cnt in zip(('center','direction'),values,per,strict=True)}
    methods['interaction']={'minimum':parts(F(int(deepest),n)),'maximum':parts(F(int(biggest),n)),
                            'minimum_attained_in_state_types':sorted(low_kinds),'maximum_attained_in_state_types':sorted(high_kinds)}
    return {**methods,'lower_ratio':str(lo),'upper_ratio':str(hi),'component_seed_trials':n,
            'singleton_exclusive_comparison_components':singleton//seed_count,'singleton_component_seed_trials':singleton,
            'e490_interaction_absolute_cap':parts(F(bounds,n)),'singleton_bound_and_cohort_bound_verified':True,
            'base_nonpositive_direction_blocked_center':blocked_center,'counter_nonpositive_direction_blocked_direction':blocked_direction,
            'aggregated_breakpoint_or_endpoint_states':len(knots),'all_exact_breakpoint_and_open_interval_states':nstates,
            'coincident_center_and_direction_interior_cutoffs':sum(lo<x<hi and x in cuts_d for x in cuts_c),
            'closed_endpoint_strict_counts':{'lower':dict(zip(CELLS,map(int,first),strict=True)),
                                             'upper':dict(zip(CELLS,map(int,last),strict=True))}}


def summaries(profiles,raw,published,scopes,metrics,seed_count):
    reports={}
    check(set(scopes)==set(published),'exact-original-seven-strata')
    for stratum,mask in scopes.items():
        measured=raw[...,mask]
        count=int(mask.sum())
        prior=published[stratum]
        check(prior['components']==count,'exact-frozen-stratum-denominator')
        piece={}
        for i,arm in enumerate(ARMS):
            if not count:
                check(prior['arms'] is None,'empty-fixed-stratum-parity')
                continue
            prior_arm=prior['arms'][arm]
            z=measured[i]
            strict=z[:,0].astype(bool)
            pattern=Counter(''.join(str(int(x)) for x in row) for row in strict.reshape(4,-1).T)
            check(dict(pattern)==prior_arm['strict_patterns_cell_order'] and sum(pattern.values())==count*seed_count,
                  'all-r1-exact-strict-pattern-counts')
            for c,cell in enumerate(CELLS):
                existing=prior_arm['cell_means'][cell]
                by_seed=prior_arm['cell_per_seed'][cell]
                check(dict(zip(metrics,(100*z[c].mean((-1,-2))).tolist(),strict=True))==existing
                      and dict(zip(metrics,(100*z[c].mean(-1)).tolist(),strict=True))==by_seed,
                      'all-r1-exact-original-cell-point-and-per-seed-metrics')
            selected=[u for idx,u in enumerate(profiles[arm]) if mask[idx//seed_count]]
            piece[arm]={name:sweep(selected,*b,seed_count) for name,b in RANGES.items()}
        reports[stratum]={'components':count,'arms':piece or None,'exact_ratio_one_e491_metric_and_patterns_reproduced':True}
    return reports
