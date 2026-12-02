"""Exact rational finite-cohort scale sweep with independent direct ranking verification."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
import json
from random import Random


def fields(pair):
    a,b=pair
    return tuple((x+y)/2 for x,y in zip(a,b,strict=True)),tuple((x-y)/2 for x,y in zip(a,b,strict=True))


def raw_order(score):
    return tuple(sorted(range(len(score)),key=lambda i:(-score[i],i)))


def strict(a,b,pairs):
    return all(a[x]>a[y] and b[y]>b[x] for x,y in pairs)


def direct(case,r):
    old,new,pairs=case
    scaled=tuple(tuple(r*x for x in row) for row in new)
    for source,result in zip(new,scaled,strict=True):
        assert raw_order(source)==raw_order(result)
        assert [source[i]==source[j] for i,j in product(range(len(source)),repeat=2)]==[
            result[i]==result[j] for i,j in product(range(len(result)),repeat=2)]
    c0,d0=fields(old)
    c1,d1=fields(scaled)
    out=[]
    for c,d in product((0,1),repeat=2):
        a=(c0,c1)[c]
        b=(d0,d1)[d]
        f=tuple(x+y for x,y in zip(a,b,strict=True))
        s=tuple(x-y for x,y in zip(a,b,strict=True))
        out.append(int(strict(f,s,pairs)))
    return tuple(out)


def threshold_events(case):
    old,new,pairs=case
    c0,d0=fields(old)
    c1,d1=fields(new)
    old_gap=[(d0[x]-d0[y],abs(c1[x]-c1[y])) for x,y in pairs]
    new_gap=[(d1[x]-d1[y],abs(c0[x]-c0[y])) for x,y in pairs]
    if any(g<=0 for g,a in old_gap):
        center=(False,None)
    else:
        center=(True,min((g/a for g,a in old_gap if a>0),default=None))
    if any(g<=0 for g,a in new_gap):
        direction=(False,None)
    else:
        direction=(True,max((a/g for g,a in new_gap),default=F(0)))
    return center,direction


def with_thresholds(case,r,threshold=None):
    (ce,U),(di,L)=threshold_events(case) if threshold is None else threshold
    o,n,p=case
    return (int(strict(*o,p)),int(di and r>L),int(ce and (U is None or r<U)),int(strict(*n,p)))


def readout(cells):
    a,b,c,d=cells
    k=((c-a)+(d-b))/2
    l=((b-a)+(d-c))/2
    assert k+l==d-a
    return (k,l,d-c-b+a)


def event_scan(cases,lo,hi):
    assert 0<lo<=hi and cases
    initial=[0]*4
    ending=Counter()
    starting=Counter()
    for case in cases:
        thresholds=threshold_events(case)
        (ce,u),(di,l)=thresholds
        for j,t in enumerate(with_thresholds(case,lo,thresholds)):
            initial[j]+=t
        if ce and u is not None and lo<u<=hi:
            ending[u]+=1
        if di and lo<=l<=hi:
            starting[l]+=1
    points=sorted(set(ending)|set(starting)|{lo,hi})
    sweep=[]
    z=initial[:]
    for i,q in enumerate(points):
        z[2]-=ending[q]
        sweep.append((q,tuple(F(n,len(cases)) for n in z)))
        z[1]+=starting[q]
        if i+1<len(points):
            mid=(q+points[i+1])/2
            sweep.append((mid,tuple(F(n,len(cases)) for n in z)))
    for ratio,rates in sweep:
        for j in range(4):
            assert rates[j]==F(sum(direct(c,ratio)[j] for c in cases),len(cases))
    final=[readout(r) for _,r in sweep]
    assert all(x[0]>=y[0] and x[1]<=y[1] for x,y in zip(final[:-1],final[1:],strict=True))
    return sweep,final


def seed_cases():
    src=Random(494019)
    samples=[]
    for width in (2,3,6):
        for _ in range(200):
            raw=[tuple(F(src.randrange(-16,17),src.choice((1,2,4,8))) for _ in range(width)) for s in range(4)]
            comparisons=tuple(product(range(width-1),[width-1]))
            samples.append((tuple(raw[:2]),tuple(raw[2:]),comparisons))
    return samples


def run():
    witness=((tuple(map(F,('5/2','0'))),tuple(map(F,('-3/2','0')))),((F(3),F(0)),(F(-1),F(0))),((0,1),))
    stress=(( (F(2),F(0)),(F(0),F(0)) ),( (F(2),F(0)),(F(0),F(0)) ),((0,1),))
    c,direction=threshold_events(witness)
    assert c==(True,F(2)) and direction==(True,F(1,4))
    sample=[F(1,8),F(1,4),F(1),F(2),F(4)]
    checks=[direct(witness,r) for r in sample]
    assert checks==[(1,0,1,1),(1,0,1,1),(1,1,1,1),(1,1,0,1),(1,1,0,1)]
    tab=[readout(tuple(map(F,c))) for c in checks]
    assert [str(x[2]) for x in (tab[0],tab[2],tab[-1])]==['1','0','1']
    assert tab[0][0]==F(1,2) and tab[-1][0]==F(-1,2)
    coincident=tuple(direct(stress,r) for r in (F(1,2),F(1),F(2)))
    assert [v[1]+v[2] for v in coincident]==[1,0,1]
    rect=(F(1),F(0)),(F(-1),F(0))
    no_direction=(F(0),F(0)),(F(0),F(0))
    wrong=(F(-1),F(0)),(F(1),F(0))
    no_caps=(rect,rect,((0,1),))
    no_center=(no_direction,rect,((0,1),))
    no_new_direction=(rect,wrong,((0,1),))
    assert threshold_events(no_caps)==((True,None),(True,F(0)))
    assert threshold_events(no_center)==((False,None),(True,F(0)))
    assert threshold_events(no_new_direction)==((True,None),(False,None))
    for r in sample:
        assert direct(no_caps,r)==(1,1,1,1)
        assert direct(no_center,r)[2]==0
        assert direct(no_new_direction,r)[1]==0
    raw=seed_cases()
    grid=tuple(F(a,b) for a,b in ((1,32),(1,4),(1,2),(1,1),(3,2),(2,1),(10,1)))
    for case in raw:
        events=threshold_events(case)
        levels=set(grid)|{x for flag,x in events if flag and x is not None and x>0}
        for r in levels:
            assert direct(case,r)==with_thresholds(case,r,events)
    cohort=raw[:24]+[witness,stress]
    sweep,effect=event_scan(cohort,F(1,32),F(10))
    hull=[[str(min(row[col] for row in effect)),str(max(row[col] for row in effect))] for col in range(3)]
    assert hull[0]==[str(effect[-1][0]),str(effect[0][0])] and hull[1]==[str(effect[0][1]),str(effect[-1][1])]
    return {'study':'kam-e494-generated-exact-rescale-factorial-v1','generated_only':True,
            'tested_random_score_cases':len(raw),'tested_grid_levels_including_exact_per_case_breakpoints':True,
            'native_rank_and_all_exact_ties_preserved':True,'zero_contrasts_and_nonpositive_gaps_explicitly_checked':True,'explicit_score_witness_positive_scale_grid':[str(x) for x in sample],
            'explicit_score_cell_order':['ordinary','direction_only','center_only','both'],
            'explicit_score_witness_cells':checks,'explicit_center_upper_strict_cutoff':'2','explicit_direction_lower_strict_cutoff':'1/4',
            'interaction_endpoint_interior_endpoint':['1','0','1'],'coincident_threshold_right_left_and_point':[1,0,1],
            'mixed_cohort_source_cases':len(cohort),'exact_sweep_evaluated_unique_ratios':len(sweep),
            'exact_interval_envelopes_center_direction_interaction':hull,'native_scores_or_labels_opened':False}


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
