"""Exact generated overlap, full-support mixing and integer-rounding witnesses."""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations, product
from math import ceil
import json
import random


@dataclass(frozen=True)
class Witness:
    # Inference contract for the unknown failed set T:
    # goal <= sum(caps[g] for g in T).
    caps: tuple
    goal: F


def dot(a,b):
    return sum(i*j for i,j in zip(a,b,strict=True))


def sq(v):
    return dot(v,v)


def meet(rows,weights,cost):
    assert len(rows)==len(weights) and rows and all(x>=0 for x in weights)
    assert all(len(row.caps)==len(cost) for row in rows)
    loads=tuple(dot(weights,c) for c in zip(*(r.caps for r in rows),strict=True))
    excess=tuple(max(0,w-c) for w,c in zip(loads,cost,strict=True))
    endpoint=dot(weights,(r.goal for r in rows))-sum(excess)
    return endpoint,loads,excess


def exact_score_witness(contrast,weight,floor,norm_upper):
    # Embed q=e_(d+1) and the contrast in the orthogonal first d coordinates.
    # Thus the identity score baseline is zero and the matrix Frobenius ball
    # permits exactly the Euclidean unit ball for its last row.
    assert all(sq(a)==1 for a in contrast)
    u=tuple(dot(weight,col) for col in zip(*contrast,strict=True))
    assert norm_upper>=0 and sq(u)<=norm_upper**2
    return Witness(tuple(x*(floor+1) for x in weight),floor*sum(weight)-norm_upper)


def incidence(n,support,minimum):
    assert all(0<=g<n for g in support) and 0<=minimum<=len(support)
    return Witness(tuple(F(int(g in support)) for g in range(n)),F(minimum))


def rounded_union(n,supports,counts,weights):
    cells=[incidence(n,s,k) for s,k in zip(supports,counts,strict=True)]
    endpoint,load,excess=meet(cells,weights,(F(1),)*n)
    assert all(x<=1 for x in load) and not any(excess)
    union=frozenset().union(*supports)
    return union,ceil(endpoint),endpoint


def pair_counts(contrast,floor,norm_upper):
    n=len(contrast)
    edges=list(combinations(range(n),2))
    for pair in edges:
        row=exact_score_witness(contrast,tuple(F(int(i in pair)) for i in range(n)),floor,norm_upper)
        assert row.goal>0
        assert all(row.caps[g]==0 for g in range(n) if g not in pair)
    return edges


def triangle():
    a=((F(1),F(0)),(F(-3,5),F(4,5)),(F(-3,5),F(-4,5)))
    edges=pair_counts(a,F(3,4),F(6,5))
    sets=tuple(frozenset(x) for x in edges)
    assert all(b&c for b,c in combinations(sets,2))
    union,lb,x=rounded_union(3,sets,[1,1,1],[F(1,2)]*3)
    assert union==frozenset(range(3)) and x==F(3,2) and lb==2
    w=(F(1),F(0))
    assert sq(w)<=1 and sum(dot(v,w)>F(3,4) for v in a)==1
    return {"pair_rows":len(edges),"best_disjoint_count":1,"fractional_count":str(x),
            "rounded_lower_and_actual_minimum_failures":lb}


def identical_support():
    a=((F(1),F(0)),(F(-1),F(0)),(F(0),F(1)),(F(0),F(-1)))
    weights=((F(1),F(1),F(1,10),F(1,10)),(F(1,10),F(1,10),F(1),F(1)))
    goal=F(3,5)
    rows=tuple(exact_score_witness(a,w,goal,F(0)) for w in weights)
    assert all(len(r.caps)==4 and all(x>0 for x in r.caps) and 0<r.goal<max(r.caps) for r in rows)
    # Every individual group restriction is feasible, so no singleton is forced.
    assert all(dot(x,x)>goal for x in a)
    val,load,excess=meet(rows,(F(25,44),)*2,(F(1),)*4)
    assert load==(F(1),)*4 and not any(excess) and val==F(3,2)
    # Normalizing the original witness rows, as in E617, preserves the certificate.
    normalized=tuple(Witness(tuple(i/sum(w) for i in r.caps),r.goal/sum(w))
                     for r,w in zip(rows,weights,strict=True))
    assert meet(normalized,(F(5,4),)*2,(F(1),)*4)[0]==val
    w=(F(7,10),F(7,10))
    assert sq(w)<=1 and sum(dot(v,w)<=goal for v in a)==ceil(val)==2
    # If cap support is treated only as incidence, the two identical rows remain one count.
    return {"group_count":4,"each_complete_support_count_only_lower":1,"any_disjoint_count_addition":1,
            "same_roster_signed_cap_rows_lower":ceil(val),"attained_failures":2,
            "fractional_signed_cap_bound":str(val)}


def k5():
    n=5
    a=tuple(tuple(F(int(i==j)) for j in range(n)) for i in range(n))
    edges=pair_counts(a,F(3,4),F(10,7))
    pair_rows=tuple(frozenset(x) for x in edges)
    assert len(edges)==10
    _,lb,fractional=rounded_union(n,pair_rows,(1,)*len(edges),(F(1,4),)*len(edges))
    assert fractional==F(5,2) and lb==3
    half=(F(1,2),)*n
    assert all(dot(incidence(n,k,1).caps,half)>=1 for k in pair_rows)
    triangles=[]
    for vertices in combinations(range(n),3):
        pool=frozenset(vertices)
        parts=tuple(e for e in pair_rows if e<=pool)
        sub,k,certificate=rounded_union(n,parts,(1,)*3,(F(1,2),)*3)
        assert certificate==F(3,2) and k==2 and sub==pool
        triangles.append(sub)
    all_upper,k,dual=rounded_union(n,triangles,(2,)*len(triangles),(F(1,6),)*len(triangles))
    assert all_upper==frozenset(range(n)) and dual==F(10,3) and k==4
    w=a[0]
    assert sq(w)<=1 and sum(dot(v,w)<=F(3,4) for v in a)==k
    return {"pair_rows":len(edges),"first_layer_fractional_optimum":str(fractional),
            "first_layer_rounded_lower":lb,"reused_triangle_rows":len(triangles),
            "second_layer_fractional_certificate":str(dual),"second_layer_rounded_lower":k,
            "attained_failures":4}


def fractional_identity():
    rng=random.Random(6210613)
    cases=0
    for _ in range(256):
        caps=tuple(tuple(F(rng.randint(-10,10),rng.randint(1,7)) for _ in range(3)) for _ in range(4))
        weight=tuple(F(rng.randint(0,10),rng.randint(1,7)) for _ in range(4))
        cost=tuple(F(rng.randint(0,10),rng.randint(1,7)) for _ in range(3))
        x=tuple(F(rng.randint(0,16),16) for _ in range(3))
        goals=tuple(dot(row,x)-F(rng.randint(0,10),rng.randint(1,7)) for row in caps)
        rows=tuple(Witness(r,b) for r,b in zip(caps,goals,strict=True))
        lb,w,excess=meet(rows,weight,cost)
        slack=tuple(dot(r,x)-b for r,b in zip(caps,goals,strict=True))
        slot=tuple(e-v*(a-c) for e,v,a,c in zip(excess,x,w,cost,strict=True))
        assert all(v>=0 for v in (*slot,*slack))
        assert dot(x,cost)-lb==dot(weight,slack)+sum(slot)>=0
        cases+=1
    row=Witness((F(3),),F(3))
    claimed,loads,over=meet((row,),(F(1),),(F(1),))
    assert claimed==1 and loads==(F(3),) and over==(F(2),)
    # The full weighted RHS 3 is infeasible as a lower claim for a one-group failure.
    assert row.goal>1 and dot(row.caps,(F(1),))>=row.goal
    return {"rational_signed_fractional_cases":cases,"overload_penalty_required":True}

if __name__=="__main__":
    report={"generated_only":True,"triangle":triangle(),"identical_full_support_mixing":identical_support(),
            "recursive_k5_cover":k5(),**fractional_identity()}
    print(json.dumps(report,sort_keys=True,separators=(",",":")))
