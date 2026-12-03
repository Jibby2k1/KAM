"""Independent exact enumeration for the top-k forward-KL projection."""

from decimal import Decimal, localcontext
from fractions import Fraction as F
from itertools import combinations
import json
from math import prod

from numeric_e609 import closest, fixed_roster, ordinal_topk, strict_approximation


def compositions(total, width):
    if width==1:
        if total>0:
            yield (total,)
        return
    for cut in range(1,total-width+2):
        for suffix in compositions(total-cut,width-1):
            yield (cut,*suffix)


def likelihood(q, weights):
    # For fixed p_i=a_i/N, D(p||q)=-log(product q_i^a_i)/N+constant.
    return prod(x**a for x,a in zip(q,weights,strict=True))


def enumeration_level(p, target, roster):
    # Enumerate every putative strict raised set instead of sorting water levels.
    found=[]
    for n in range(len(roster)+1):
        for a in combinations(roster,n):
            m=(p[target]+sum(p[j] for j in a))/(n+1)
            if all((p[j]<m)==(j in a) for j in roster):
                found.append((m,set(a)))
    assert len(found)==1
    return found[0]


def kkt(p,q,target,roster):
    alpha={j:1-p[j]/q[j] for j in roster}
    assert sum(q)==1 and min(q)>0
    assert all(q[j]>=q[target] and alpha[j]>=0 and alpha[j]*(q[j]-q[target])==0
               for j in roster)
    assert -p[target]/q[target]+1+sum(alpha.values())==0
    assert all(-p[j]/q[j]+1-alpha.get(j,0)==0 for j in range(len(q)) if j!=target)


def exchange_to_top(p,q,target,roster,top):
    frozen=set(roster)
    result=list(q)
    swaps=0
    for i,j in zip(sorted(frozen-set(top)),sorted(set(top)-frozen),strict=True):
        assert p[j]>=p[i] and result[i]>=result[target]
        if result[j]<result[target]:
            result[i],result[j]=result[j],result[i]
            swaps+=1
    assert all(result[j]>=result[target] for j in top)
    return tuple(result),swaps


def exhaustive():
    fixed_cases=global_cases=compared=exchange_cases=swaps=improved_exchange_cases=strict_checks=0
    for n,total in ((2,10),(3,11),(4,10),(5,9)):
        weights=tuple(compositions(total,n))
        simplex=[tuple(F(w,total) for w in row) for row in weights]
        for a,p in zip(weights,simplex,strict=True):
            grid_likelihood=[likelihood(q,a) for q in simplex]
            for t in range(n):
                others=tuple(i for i in range(n) if i!=t)
                challengers=[tuple(j for j in others if q[j]>=q[t]) for q in simplex]
                for k in range(1,n):
                    top,m,q,raised=closest(p,t,k)
                    score=likelihood(q,a)
                    assert all(q[j]>=q[t] for j in top)
                    assert all(p[j]>=p[i] for i in set(others)-set(top) for j in top)
                    for roster in combinations(others,k):
                        mf,qf,af=fixed_roster(p,t,roster)
                        mi,ai=enumeration_level(p,t,roster)
                        assert (mf,set(af))==(mi,ai)
                        kkt(p,qf,t,roster)
                        assert score>=likelihood(qf,a)
                        fixed_cases+=1
                    for x,eligible,xscore in zip(simplex,challengers,grid_likelihood,strict=True):
                        if len(eligible)>=k:
                            assert score>=xscore
                            compared+=1
                            if n<=4:
                                shifted,changed=exchange_to_top(p,x,t,eligible[:k],top)
                                revised=likelihood(shifted,a)
                                assert revised>=xscore
                                improved_exchange_cases+=revised>xscore
                                swaps+=changed
                                exchange_cases+=1
                    prev=F(0)
                    for power in (2,5,8):
                        strict=strict_approximation(q,t,top,power)
                        now=likelihood(strict,a)
                        assert all(strict[j]>strict[t] for j in top) and sum(strict)==1
                        assert t not in ordinal_topk(strict,k) and prev<now<score
                        prev=now
                        strict_checks+=1
                    global_cases+=1
    return {"all_roster_kkt_and_independent_active_subset_checks":fixed_cases,
            "all_probability_target_k_checks":global_cases,
            "exact_weakly_feasible_simplex_grid_comparisons":compared,
            "strongest_rival_exchanges_checked":exchange_cases,"coordinate_swaps":swaps,
            "strict_objective_improvements_for_exchange":improved_exchange_cases,
            "strict_approximation_checks":strict_checks}


def dec(x):
    return Decimal(x.numerator)/Decimal(x.denominator)


def kl(p,q):
    return sum(dec(x)*(dec(x/y).ln()) for x,y in zip(p,q,strict=True))


def analytic_examples():
    a=(F(3,5),F(1,5),F(1,5))
    t,k=0,1
    first=fixed_roster(a,t,(1,))
    alternate=fixed_roster(a,t,(2,))
    assert first[0]==alternate[0]==F(2,5)
    assert first[1]!=alternate[1] and likelihood(first[1],(3,1,1))==likelihood(alternate[1],(3,1,1))
    assert t in ordinal_topk(first[1],1)
    assert t not in ordinal_topk(strict_approximation(first[1],t,(1,),12),1)
    assert closest(a,2,1)[2]==a  # Already cut, no displacement needed.
    z=(F(1,4),)*4
    for target in range(4):
        for k in (1,2,3):
            assert closest(z,target,k)[2]==z  # Zero infimum irrespective of original stable tie.
    # Lowest ordinal target can remain first at a weak optimum. Highest ordinal can be excluded there.
    b=(F(1,5),F(1,5),F(3,5))
    assert 2 not in ordinal_topk(closest(b,2,1)[2],1)

    with localcontext() as ctx:
        ctx.prec=76
        mild=(F(7,10),F(2,10),F(1,10))
        mild_gap=dec(mild[1]/mild[2]).ln()
        mild_radius=kl(mild,closest(mild,1,2)[2])
        rare_checks=0
        behavior=[]
        for power in (6,12,18,24,30):
            e=F(1,2**power)
            p=(1-e-e*e,e,e*e)
            chosen,level,q,raised=closest(p,1,2)
            gap=dec(p[1]/p[2]).ln()
            radius=kl(p,q)
            assert chosen==(0,2) and raised==(2,) and level==(e+e*e)/2
            assert gap>mild_gap and 0<radius<min(mild_radius,dec(e)*Decimal(2).ln())
            mass=sum(p[j] for j in (1,*raised))
            normalized=tuple(p[j]/mass for j in (1,*raised))
            unit=(F(1,2),F(1,2))
            assert abs(radius-dec(mass)*kl(normalized,unit))<Decimal("1e-70")
            p_small=(1-3*e,2*e,e)
            r_small=kl(p_small,closest(p_small,1,2)[2])
            assert abs(r_small-dec(e)*dec(F(32,27)).ln())<Decimal("1e-70")
            assert abs(dec(p_small[1]/p_small[2]).ln()-mild_gap)<Decimal("1e-70")
            rare_checks+=2
            behavior.append((gap,radius))
        for (g,r),(b,c) in zip(behavior[:-1],behavior[1:],strict=True):
            assert g<b and r>c
    return {"exact_symmetric_multiple_minimizers":True,"weak_tie_retained_and_excluded_by_fixed_ordinal":True,
            "all_tie_or_already_excluded_radius_zero":True,"rare_mass_and_cutoff_gap_controls":rare_checks,
            "independent_entropy_times_pool_mass":True}


if __name__=="__main__":
    print(json.dumps({"generated_only":True,**exhaustive(),**analytic_examples()},sort_keys=True,separators=(",",":")))
