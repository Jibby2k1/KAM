"""Exact rational geometry independent of the Lean active-set derivation."""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json


def dot(x,y):
    return sum((a*b for a,b in zip(x,y)),Q(0))


def sq(x):
    return dot(x,x)


def sub(x,y):
    return tuple(a-b for a,b in zip(x,y))


def mul(s,x):
    return tuple(s*a for a in x)


def violations(g,h,step,m1,m2):
    return dot(g,step)+m1,dot(h,step)+m2


def formula(g,h,d,m1,m2):
    rho=dot(g,h)
    a,b=violations(g,h,d,m1,m2)
    assert -1<rho<1
    if a<=0 and b<=0:
        u,v,branch=Q(0),Q(0),"stock"
    elif a>0 and b-rho*a<=0:
        u,v,branch=a,Q(0),"g_only"
    elif b>0 and a-rho*b<=0:
        u,v,branch=Q(0),b,"h_only"
    else:
        u,v,branch=(a-rho*b)/(1-rho*rho),(b-rho*a)/(1-rho*rho),"both"
        assert u>0 and v>0
    answer=sub(sub(d,mul(u,g)),mul(v,h))
    return answer,u,v,branch


def alternative_geometry(rho,sigma,d,m1,m2):
    """Enumerate one unconstrained, two line and one vertex candidates."""
    a,b=d[0]+m1,rho*d[0]+sigma*d[1]+m2
    free=d
    first=(-m1,d[1],d[2])
    second=(d[0]-b*rho,d[1]-b*sigma,d[2])
    vertex=(-m1,(-m2+rho*m1)/sigma,d[2])
    eligible=[x for x in {free,first,second,vertex} if x[0]+m1<=0 and rho*x[0]+sigma*x[1]+m2<=0]
    assert eligible
    keyed=[(sq(sub(x,d)),x) for x in eligible]
    optimum=min(distance for distance,_ in keyed)
    equally_good=[x for cost,x in keyed if cost==optimum]
    assert len(equally_good)==1
    assert a==d[0]-first[0]
    return equally_good[0]


def rational_normals():
    for s in (Q(1,25),Q(1,3),Q(1,2),Q(1),Q(2),Q(3),Q(25)):
        det=1+s*s
        rho=(1-s*s)/det
        sigma=2*s/det
        yield rho,sigma


def exhaustive():
    comparisons=Counter()
    census=Counter()
    g=(Q(1),Q(0),Q(0))
    margins=(Q(-2,3),Q(0),Q(1,4),Q(1))
    possible=(Q(-2),Q(-1,3),Q(0),Q(1,3),Q(2))
    d3=(Q(-3,5),Q(0),Q(1,5))
    for rho,sigma in rational_normals():
        h=(rho,sigma,Q(0))
        assert sq(h)==sq(g)==1 and -1<rho<1
        for x,y,z,m1,m2 in product(possible,possible,d3,margins,margins):
            d=(x,y,z)
            got,lam,eta,branch=formula(g,h,d,m1,m2)
            assert got==alternative_geometry(rho,sigma,d,m1,m2)
            assert got==formula(h,g,d,m2,m1)[0]
            f1,f2=violations(g,h,got,m1,m2)
            assert lam>=0 and eta>=0 and f1<=0 and f2<=0 and lam*f1==eta*f2==0
            assert sq(sub(d,got))==lam*lam+2*lam*eta*rho+eta*eta
            census[branch]+=1
            if branch=="stock":
                assert got==d
            if branch in ("g_only","h_only") and f1==f2==0:
                comparisons["binding_tie_at_single_positive_multiplier"]+=1
            if branch=="both" and min(violations(g,h,d,m1,m2))<=0:
                comparisons["both_active_with_initially_nonviolated_constraint"]+=1
            for slack1,slack2,offset in ((Q(0),Q(0),Q(0)),(Q(1,3),Q(1),Q(-1)),
                                          (Q(2),Q(0),Q(0)),(Q(0),Q(3),Q(5,8))):
                u=-m1-slack1
                v=(-m2-slack2-rho*u)/sigma
                candidate=(u,v,z+offset)
                c1,c2=violations(g,h,candidate,m1,m2)
                assert c1<=0 and c2<=0
                excess=sq(sub(candidate,d))-sq(sub(got,d))
                gap=sq(sub(candidate,got))
                assert excess==gap-2*lam*c1-2*eta*c2 and excess>=gap
                assert (excess==0)==(got==candidate)
                if m1+m2>0:
                    assert (m1+m2)**2 <= (2+2*rho)*sq(candidate)
                    comparisons["positive_combined_margin_norm_bounds"]+=1
                comparisons["feasible_candidate_excess_checks"]+=1
    assert sum(census.values())==8400
    assert set(census)=={"stock","g_only","h_only","both"}
    assert comparisons["binding_tie_at_single_positive_multiplier"]>0
    assert comparisons["both_active_with_initially_nonviolated_constraint"]>0
    return dict(census),dict(comparisons)


def special_cases():
    g=(Q(1),Q(0),Q(0))
    h=(Q(-3,5),Q(4,5),Q(0))
    d=(Q(2),Q(2),Q(0))
    m1=m2=Q(1,10)
    first=sub(d,mul(max(Q(0),dot(g,d)+m1),g))
    seq=sub(first,mul(max(Q(0),dot(h,first)+m2),h))
    assert violations(g,h,seq,m1,m2)[0]>0
    correct,*_=formula(g,h,d,m1,m2)
    assert violations(g,h,correct,m1,m2)==(0,0)
    for u,v in product((Q(-1),Q(0),Q(1,3),Q(2)),repeat=2):
        # Opposed normals require simultaneously v≤-u and v≥threshold.
        summed=u+v
        exact=(-(u),Q(0),Q(0))
        if summed<=0:
            assert max(violations(g,mul(-1,g),exact,u,v))<=0
        else:
            assert v>-u
    unit_h=(Q(0),Q(1),Q(0))
    p,*_=formula(g,unit_h,(Q(1),Q(1),Q(0)),Q(1,4),Q(1,4))
    assert max(violations(g,unit_h,p,Q(1,4),Q(1,4)))==0
    l=lambda normal,smooth:dot(normal,p)+smooth/2*sq(p)
    assert l(g,Q(1,2))<0 and l(unit_h,Q(1,2))<0
    assert l(g,Q(8))>0 and l(unit_h,Q(8))>0
    return {"sequential_clips_can_break_first_margin":True,
            "exact_opposed_feasible_if_and_only_if_sum_margin_nonpositive":True,
            "separate_quadratic_penalty_needed_for_finite_descent":True}


if __name__=="__main__":
    branches,checks=exhaustive()
    print(json.dumps({"exact_four_case_branch_counts":branches,"independent_checks":checks,
                      "boundary_examples":special_cases(),"no_model_or_optimizer_data":True},
                     sort_keys=True,indent=2))
