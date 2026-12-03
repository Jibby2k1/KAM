"""Exact normalized candidate-bank realization and finite rank bounds."""

from collections import Counter
from fractions import Fraction as F
from itertools import product
import json
import random


N=4
D=5
L=F(257)
ALPHA=F(6,5)


def dot(x,y):
    return sum(a*b for a,b in zip(x,y,strict=True))


def eye(d,j):
    return tuple(F(int(i==j)) for i in range(d))


def pscale(s,x):
    return tuple(s*j for j in x)


def sub(x,y):
    return tuple(a-b for a,b in zip(x,y,strict=True))


def mat_vec(W,k):
    return tuple(dot(w,k) for w in W)


def energy(W,ell):
    return sum(value**2*(1 if i==j else ell)
               for i,line in enumerate(W) for j,value in enumerate(line))


def total(W):
    return sum(sum(row) for row in W)


def embed(A):
    assert len(A)==N
    return tuple(tuple(r)+(F(0),) for r in A)+((F(0),)*D,)


def diag(r):
    return tuple(tuple(F(int(i==j and i<r)) for j in range(N)) for i in range(N))


def dense(y):
    return tuple(tuple(y(i,j) for j in range(N)) for i in range(N))


def keys(v):
    return tuple(tuple(sign*F(3,5)*x+F(4,5)*e for x,e in zip(v,eye(D,D-1),strict=True))
                 for sign in (-1,1))


def physical_score(q,k,W,stock_scale=F(1)):
    return stock_scale*dot(q,k)+dot(q,mat_vec(W,k))


def bank_law():
    pair_counts=Counter()
    query_counts=Counter()
    contrast_counts=Counter()
    total_banks=0
    for i,j in product(range(N),repeat=2):
        q=eye(D,i)
        bank=keys(eye(D,j))
        assert len(bank)==2 and all(dot(row,row)==1 for row in bank)
        ways=1 if i==j else int(L)
        for _ in range(ways):
            total_banks+=1
            for signed_q,turn in product((-1,1),(-1,1)):
                u=pscale(signed_q,q)
                v=pscale(turn,sub(bank[1],bank[0]))
                assert v==pscale(turn*ALPHA,eye(D,j)) and dot(u,u)==1
                pair_counts[u,v]+=1
                query_counts[u]+=1
                contrast_counts[v]+=1
    T=4*total_banks
    assert total_banks==N+N*(N-1)*L and T==sum(pair_counts.values())
    assert (len(query_counts),len(contrast_counts),len(pair_counts))==(2*N,2*N,4*N*N)
    assert all(F(v,T)==F(1,2*N) for c in (query_counts,contrast_counts) for v in c.values())
    joint={key:F(v,T) for key,v in pair_counts.items()}
    independent={key:F(query_counts[key[0]],T)*F(contrast_counts[key[1]],T) for key in joint}
    assert sum(joint.values())==sum(independent.values())==1
    return joint,independent,total_banks


def score_law(laws):
    joint,independent,banks=laws
    V=dense(lambda i,j:F(1) if i==j else 1/L)
    tests={"all_ones":dense(lambda i,j:F(1)),
           "weighted_riesz_direction":V,
           **{f"diagonal_rank_{i}":diag(i) for i in range(1,N+1)}}
    target=(F(1,2),)*N+(F(0),)
    held=keys(target)
    assert dot(target,target)==1 and all(dot(k,k)==1 for k in held)
    summary={}
    for label,W in tests.items():
        mat=embed(W)
        sums={}
        for name,law in (("joint",joint),("product",independent)):
            pred=F(0)
            for (q,v),prob in law.items():
                i=next(i for i,t in enumerate(q) if t)
                j=next(j for j,t in enumerate(v) if t)
                g=1 if v[j]>0 else -1
                bank=keys(eye(D,j))
                lo,hi=tuple(physical_score(q,k,mat) for k in bank)
                actual=F(g)*(hi-lo)
                identity=dot(q,v)
                delta=actual-identity
                direct=dot(q,mat_vec(mat,v))
                assert delta==direct
                pred+=prob*delta**2
            if name=="joint":
                assert pred==ALPHA**2*energy(W,L)/banks
            else:
                assert pred==ALPHA**2*energy(W,F(1))/N**2
            sums[name+"_residual_energy"]=str(pred)
        before,after=tuple(physical_score(target,k,mat) for k in held)
        target_residual=after-before-ALPHA
        assert target_residual==ALPHA*total(W)/N
        sums["target_residual_gap"]=str(target_residual)
        sums["unnormalized_energy"]=str(energy(W,L))
        sums["unnormalized_joint_squared_margin_efficiency"]=str(total(W)**2/energy(W,L))
        summary[label]=sums
    S=N+F(N*(N-1),L)
    assert F(summary["weighted_riesz_direction"]["unnormalized_joint_squared_margin_efficiency"])==S
    assert F(summary["all_ones"]["product_residual_energy"])==ALPHA**2
    assert F(summary["all_ones"]["target_residual_gap"])==ALPHA*N
    return {"banks":banks,"endpoint_occurrences":2*banks,
            "signed_dyad_support":len(joint),"both_marginals_exactly_equal":True,
            "positive_all_dyads":all(v>0 for v in joint.values()),
            "case_values":summary,"exact_unconstrained_joint_efficiency_squared":str(S),
            "normalized_actual_target_to_joint_energy_sharp_ratio_squared":str(banks*S/N**2)}


def rank_cases():
    rng=random.Random(628202)
    checked=0
    for n,r,ell in product((2,3,4,5),(1,2,3),(F(5,4),F(2),F(10),F(257))):
        if r>n:
            continue
        m=n*(n-1)
        S=n+F(m,ell)
        for _ in range(10):
            A=tuple(tuple(F(rng.randint(-4,5)) for _ in range(r)) for _ in range(n))
            B=tuple(tuple(F(rng.randint(-4,5)) for _ in range(r)) for _ in range(n))
            W=tuple(tuple(dot(a,b) for b in B) for a in A)
            e=energy(W,ell)
            if not e:
                continue
            d=sum(W[i][i] for i in range(n))
            assert d*d<=r*energy(W,F(1))
            off=total(W)-d
            q=sum(W[i][j]**2 for i,j in product(range(n),repeat=2) if i!=j)
            assert off**2<=m*q
            margin=total(W)
            c=1-1/ell
            ell_trace=r+m/(ell-1)
            ell_tail=S-(n-r)*c*c
            mul=margin/e
            target=tuple(tuple((1 if i==j else 1/ell)-mul*W[i][j] for j in range(n)) for i in range(n))
            assert energy(target,ell)==S-margin**2/e
            assert energy(target,ell)>=energy(target,F(1))>=(n-r)*c*c
            assert margin**2<=e*min(S,ell_trace,ell_tail)
            if r<n:
                assert ell_tail<S
            checked+=1
    assert 1+F(4*3,257-1)==F(67,64)
    return {"asymmetric_rank_factor_cases":checked,"n4_l257_sharpened_rank_one_bound_squared":"67/64"}


def strict_rescue_case():
    target=(F(1,2),)*N+(F(0),)
    lower_key,upper_key=keys(target)
    stock_scale=F(-3,8)
    zero=embed(diag(0))
    raw_baseline=(physical_score(target,upper_key,zero,stock_scale)
                  - physical_score(target,lower_key,zero,stock_scale))
    full=dense(lambda i,j:F(1,2) if i==j else F(0))
    full_mat=embed(full)
    raw_full=(physical_score(target,upper_key,full_mat,stock_scale)
              - physical_score(target,lower_key,full_mat,stock_scale))
    rank_two_ceiling=2+F(N*(N-1),L-1)
    positive_rescue_threshold=-N*stock_scale
    assert energy(full,L)==1 and raw_baseline==F(-9,20) and raw_full==F(3,20)
    assert rank_two_ceiling==F(131,64) < positive_rescue_threshold**2
    return {"joint_unnormalized_energy_cap":"1","stock_raw_margin":str(raw_baseline),
            "rank_two_squared_efficiency_upper":str(rank_two_ceiling),
            "required_residual_matrix_sum_for_tie":str(positive_rescue_threshold),
            "rank_at_most_two_cannot_tie_or_rescue":True,
            "full_rank_witness_raw_margin":str(raw_full)}


if __name__=="__main__":
    out={"generated_only":True,"literal_candidate_reference":score_law(bank_law()),
         "strict_rescue_fixture":strict_rescue_case(),**rank_cases()}
    print(json.dumps(out,sort_keys=True,separators=(",",":")))
