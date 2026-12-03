"""Independent exact arithmetic controls for exposed-key writes."""
from fractions import Fraction as Q
import json
import random


def weighted_expectation(w, values):
    total = sum(w)
    return sum(a*b for a,b in zip(w,values,strict=True))/total


def rows_by_lift():
    rng=random.Random(723017)
    cases=0
    for _ in range(256):
        keys=[rng.randrange(-5,6) for _ in range(12)]
        group_keys=sorted(set(keys))
        if len(group_keys)==1:
            keys[0]+=1
            group_keys=sorted(set(keys))
        w=[Q(rng.randrange(1,19),rng.randrange(1,12)) for _ in keys]
        raw=[Q(rng.randrange(-21,22),rng.randrange(1,13)) for _ in keys]
        x=Q(rng.randrange(1,12),rng.randrange(1,12))
        grouped=[]
        for g in group_keys:
            slots=[i for i,k in enumerate(keys) if k==g]
            mass=sum(w[i] for i in slots)
            mean=sum(w[i]*raw[i] for i in slots)/mass
            grouped.append((g,mass,mean))
        wc=[mass*x**k for k,mass,_ in grouped]
        score=[f for _,_,f in grouped]
        actual=weighted_expectation(wc,score)
        assert actual==weighted_expectation([mass*x**k for mass,k in zip(w,keys,strict=True)],raw)
        at=-1 if x>=1 else 0
        assert wc[at]/sum(wc)>=grouped[at][1]/sum(w)
        ceiling=max(score)
        exposed_min=min((ceiling-score[i])*grouped[i][1]/sum(w) for i in (0,len(group_keys)-1))
        assert actual<=ceiling-exposed_min
        cases+=1
    return cases


def exposure_ray_controls():
    groups=((-2,Q(1),Q(-2)), (0,Q(2),Q(7)), (3,Q(5),Q(1)))
    radius=max(abs(u-groups[-1][-1]) for _,_,u in groups)
    delta=min(groups[-1][0]-g for g,_,_ in groups[:-1])
    out={}
    previous=Q(9)
    for t in (0,1,2,5,10,20):
        x=Q(2)**t
        mass=[w*x**k for k,w,_ in groups]
        ratio=Q(sum(w for _,w,_ in groups[:-1]),groups[-1][1])
        gap=abs(weighted_expectation(mass,[f for _,_,f in groups])-groups[-1][-1])
        assert gap<=radius*ratio*x**(-delta) and gap<=previous
        for g,(k,w,f) in enumerate(groups[:-1]):
            assert mass[g]/sum(mass)<=w/groups[-1][1]*x**(-delta)
        previous=gap
        out[str(t)]=str(gap)
    return out


def three_key():
    assert weighted_expectation([Q(1),Q(1),Q(1)],[0,1,0])==Q(1,3)
    p=(Q(1,4),Q(1,2),Q(1,4))
    assert sum(p)==1 and all(x>0 for x in p) and p[1]==Q(1,2)>Q(1,3)
    for i in range(1,301):
        x=Q(i,37)
        assert x/(1+x+x*x)<=Q(1,3)
        assert (x/(1+x+x*x)==Q(1,3))==(x==1)
    return {"uniform_base_exact_global_maximum":"1/3","positive_unrestricted_row_write":"1/2",
            "exposed_floor_general_upper":"2/3","rational_exponent_probes":300}


def antipodal_midpoint():
    # Arbitrary distinct exposed keys ±e1,±e2, with the E700 two-coordinate readout.
    def write(x):
        p=[Q(1),Q(1),x,1/x]
        z=sum(p)
        return ((p[0]+p[1])/z,(p[2]-p[3])/z)
    pos,neg=write(Q(4)),write(Q(1,4))
    midpoint=tuple((a+b)/2 for a,b in zip(pos,neg,strict=True))
    s,b=midpoint
    assert pos==(Q(8,25),Q(3,5)) and neg==(Q(8,25),Q(-3,5))
    assert 2*s-1+b*b==Q(-9,25)
    assert s*s/4<(1-s)**2/4
    return {"reachable_scores":[list(map(str,pos)),list(map(str,neg))],
            "unreachable_midpoint":list(map(str,midpoint))}


print(json.dumps({
    "study":"kam-e723-exposed-key-write-limit-v1",
    "rational_group_compression_and_bound_cases":rows_by_lift(),
    "strict_ray_errors_at_exponents_2_pow_t":exposure_ray_controls(),
    "three_key":three_key(),"e700_all_exposed_nonconvex_example":antipodal_midpoint()
},sort_keys=True,indent=2))
