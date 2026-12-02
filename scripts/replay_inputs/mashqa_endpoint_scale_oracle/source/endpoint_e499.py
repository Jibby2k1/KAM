"""Exact positive endpoint-ratio feasibility and finite shared-ratio aggregates."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product


METHODS=('true','conditional')
BANDS={'near_native_reciprocal':(F(9,10),F(10,9)), 'wide_reciprocal':(F(1,2),F(2))}
SCALES=tuple(sorted({F(1),*(x for b in BANDS.values() for x in b)}))


def need(x,code):
    if not x:
        raise ValueError('e499-'+code)


@dataclass(frozen=True)
class Profile:
    guard: bool
    lower: F
    upper: F | None
    raw_strict: bool
    nominal_sign: int
    strictly_contrasted_in_both: bool

    @property
    def exists(self):
        return self.guard and (self.upper is None or self.lower<self.upper)

    @property
    def uniform(self):
        return self.guard and self.lower==0 and self.upper is None

    def passes(self,r):
        return self.guard and self.lower<r and (self.upper is None or r<self.upper)

    def intersects(self,l,h):
        return self.exists and self.lower<h and (self.upper is None or l<self.upper)


def interval(margins):
    guard=True
    low=(0,1)
    high=None
    nominal=None
    raw,tie_free=True,True
    for a,b in margins:
        guard=guard and (a!=0 or b>0)
        raw=raw and a>0 and b>0
        tie_free=tie_free and a!=0 and b!=0
        v=a+b
        nominal=v if nominal is None else min(nominal,v)
        if a>0 and -b*low[1]>a*low[0]:
            low=(-b,a)
        if a<0 and (high is None or b*high[1]<(-a)*high[0]):
            high=(b,-a)
    need(nominal is not None,'all-required-exclusive-comparisons-present')
    p=Profile(guard,F(*low),F(*high) if high is not None else None,raw,
              (1 if nominal>0 else -1 if nominal<0 else 0),tie_free)
    need(p.passes(F(1))==(p.nominal_sign>0) and (not raw or p.uniform)
         and (not tie_free or p.uniform==raw),'e498-exact-interval-and-no-tie-invariants')
    return p


def integer_rows(rows):
    exact=[[float(x).as_integer_ratio() for x in row] for row in rows]
    scale=max(d for row in exact for _,d in row)
    need(all(scale%d==0 for row in exact for _,d in row),'native-finite-binary64-dyadic-scores')
    return [[n*(scale//d) for n,d in row] for row in exact]


def require_stable(values,archived,scales):
    order=tuple(map(int,archived))
    need(len(order)==len(values) and set(order)==set(range(len(values))),'full-one-query-candidate-replay')
    for i,j in zip(order[:-1],order[1:],strict=True):
        a,b=values[i],values[j]
        orig_sign=(a>b)-(a<b)
        need(orig_sign>0 or (orig_sign==0 and i<j),'exact-original-score-order-and-tie-break')
        for scale in scales:
            left,right=scale.numerator*a,scale.numerator*b
            need((left>right)-(left<right)==orig_sign,'sampled-positive-scale-native-order-and-tie-parity')


def from_arrays(s,sr,c,cr,paired,nseeds):
    """Same occurrence coordinates and directed fields as E484, with two ratio parameters fixed to one."""
    out={name:[] for name in METHODS}
    for a,b in paired.pairs:
        l,r=slice(*paired.offsets[a:a+2]),slice(*paired.offsets[b:b+2])
        x,y=paired.support[a],paired.support[b]
        exclusive=tuple(product(sorted(x-y),sorted(y-x)))
        need(bool(exclusive),'exact-source-exclusive-product')
        for seed in range(nseeds):
            raw=(s[seed,l],s[seed,r],c[seed,l],c[seed,r])
            ranks=(sr[seed,l],sr[seed,r],cr[seed,l],cr[seed,r])
            f,g,h,k=integer_rows(raw)
            for idx,(bank,ordering) in enumerate(zip((f,g,h,k),ranks,strict=True)):
                require_stable(bank,ordering,SCALES if idx%2==0 else (F(1),))
            need(all(x-y==u-v for x,y,u,v in zip(f,g,h,k,strict=True)),
                 'original-stock-conditional-exact-ratio-one-direction-fields')
            profiles=[interval(((left[i]-left[j],right[j]-right[i]) for i,j in exclusive))
                      for left,right in ((f,g),(h,k))]
            need(profiles[0].nominal_sign==profiles[1].nominal_sign,'nominal-direction-sign-identical')
            for name,p in zip(METHODS,profiles,strict=True):
                out[name].append(p)
    return out


def totals(q):
    return {'native_strict_reversal':sum(p.raw_strict for p in q),
            'nominal_oracle_ratio_one':sum(p.nominal_sign>0 for p in q),
            'uniform_over_all_positive_ratios':sum(p.uniform for p in q),
            'individually_feasible_some_positive_ratio':sum(p.exists for p in q),
            'infeasible_for_all_positive_ratios':sum(not p.exists for p in q),
            'no_native_cross_exclusive_ties':sum(p.strictly_contrasted_in_both for p in q),
            'all_ratio_success_with_native_tie':sum(p.uniform and not p.raw_strict for p in q),
            'native_failure_positive_nominal_direction':sum(not p.raw_strict and p.nominal_sign>0 for p in q),
            'native_failure_zero_nominal_direction':sum(not p.raw_strict and p.nominal_sign==0 for p in q),
            'native_failure_negative_nominal_direction':sum(not p.raw_strict and p.nominal_sign<0 for p in q)}


def part(count,denominator):
    return {'component_seed_count':count,'fraction':str(F(count,denominator)),
            'percentage_points_or_percent':100*float(F(count,denominator))}


def sweep(prof,lo,hi):
    n=len(prof['true'])
    need(0<lo<=hi and n>0 and len(prof['conditional'])==n,'same-fixed-cohort-positive-closed-band')
    opening={k:Counter() for k in METHODS}
    closing={k:Counter() for k in METHODS}
    first=[]
    last=[]
    checked={}
    for method in METHODS:
        q=prof[method]
        first.append(sum(p.passes(lo) for p in q))
        last.append(sum(p.passes(hi) for p in q))
        for p in q:
            if p.exists:
                if lo<=p.lower<hi:
                    opening[method][p.lower]+=1
                if p.upper is not None and lo<p.upper<=hi:
                    closing[method][p.upper]+=1
        checked[method]={'individually_feasible_some_ratio_in_band':sum(p.intersects(lo,hi) for p in q),
                         'robust_for_every_ratio_in_band':sum(p.passes(lo) and p.passes(hi) for p in q)}
    events={lo,hi}|{x for mapping in (opening,closing) for k in METHODS for x in mapping[k]}
    val=first[:]
    kinds=('true','conditional','conditional_minus_true')
    mins={k:n+1 for k in kinds}
    maxs={k:-n-1 for k in kinds}
    states=0
    def observe():
        nonlocal states
        states+=1
        for k,x in zip(kinds,(*val,val[1]-val[0]),strict=True):
            mins[k]=min(mins[k],x)
            maxs[k]=max(maxs[k],x)
    for x in sorted(events):
        for i,k in enumerate(METHODS):
            val[i]-=closing[k][x]
        observe()
        if x<hi:
            for i,k in enumerate(METHODS):
                val[i]+=opening[k][x]
            observe()
    need(val==last,'common-ratio-sweep-final-state-independently-recomputed')
    need(all(checked[k]['robust_for_every_ratio_in_band']<=mins[k]<=maxs[k]<=checked[k]['individually_feasible_some_ratio_in_band']
             for k in METHODS),'e498-common-ratio-bounded-by-individual-robust-and-existential-counts')
    return {'lower_ratio':str(lo),'upper_ratio':str(hi),'exact_boundaries_including_closed_endpoints':len(events),
            'distinct_tested_boundary_or_open_interval_states':states,'individual_case_bounds':checked,
            'same_ratio_extrema':{k:{'minimum':part(mins[k],n),'maximum':part(maxs[k],n)} for k in kinds}}


def summarize(profiles,mask,nseeds):
    chosen={k:[q for i,q in enumerate(profiles[k]) if mask[i//nseeds]] for k in METHODS}
    groups=sum(mask)
    n=int(groups*nseeds)
    need(all(len(x)==n for x in chosen.values()),'complete-fixed-mask-and-seed-count')
    if not n:
        return {'components':0,'component_seed_trials':0,'pooled':None,'bands':None}
    points={k:totals(p) for k,p in chosen.items()}
    need(points['true']['nominal_oracle_ratio_one']==points['conditional']['nominal_oracle_ratio_one'],
         'exact-nominal-support-direction-rate-parity')
    return {'components':int(groups),'component_seed_trials':n,
            'pooled':{k:{f:part(v,n) for f,v in p.items()} for k,p in points.items()},
            'bands':{k:sweep(chosen,*band) for k,band in BANDS.items()}}


def compare_legacy(profiles,grade471,grade484,nseeds):
    old,new=(totals(profiles[k]) for k in METHODS)
    n=len(profiles['true'])
    x=grade484['transition_counts']['conditional']
    original_checks={'original_strict_success':old['native_strict_reversal'],
                     'original_failure_positive_direction':old['native_failure_positive_nominal_direction'],
                     'original_failure_zero_direction':old['native_failure_zero_nominal_direction'],
                     'original_failure_wrong_direction':old['native_failure_negative_nominal_direction'],
                     'strict_post_correction_success':new['native_strict_reversal'],
                     'finite_difference_changed':0}
    need(grade484['trials']==n and grade484['pairs']*nseeds==n and grade484['seed_count']==nseeds
         and all(x[f]==v for f,v in original_checks.items()),'exact-e484-ratio-one-transition-and-direction-parity')
    expected=grade471['exact_direction_audit']['conditional']
    need(expected['exact_difference_vector_changes']==expected['any_direction_sign_changes']==0
         and expected['strict_direction_improvable_component_seed_cases']==new['nominal_oracle_ratio_one']
         and float(expected['maximum_absolute_difference_drift'])==0.0
         and F(expected['max_absolute_difference_drift_exact'])==0,'exact-e471-ratio-one-direction-audit')
    for k,d in zip(METHODS,(old,new),strict=True):
        want=grade471['strata']['all_components']['means'][k]['strict_exclusive']
        need(want==float(F(d['native_strict_reversal'],n)),'exact-e471-ratio-one-native-strict-parity')
