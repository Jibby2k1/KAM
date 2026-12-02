"""Exact training design objectives and label-free target direction selection."""
from fractions import Fraction
from itertools import product
from time import perf_counter

import numpy as np
from sympy import ZZ
from sympy.polys.matrices import DomainMatrix

import design
import schedule

SEEDS=(423031,423047,423059,423071,423097)
TOY=423019
RHO_DEN=100
TARGET_DIRECTION=0


def scales(h):
    design.require(h in (3,6),"E423 fixed axis scale dimensions")
    n=h//2
    return np.asarray([1]*(h-n)+[4]*n,dtype=np.int64)


def kappa(h):
    s=scales(h)**2
    return (s[:,None]*s[None,:]).ravel()


def fraction_report(x):
    return {"exact_numerator":x.numerator,"exact_denominator":x.denominator,"binary64":float(x)}


def matrix(A):
    return DomainMatrix.from_list(A.tolist(),ZZ)


def counterexample():
    a=np.array([[2,0],[1,0],[0,2],[0,1]],dtype=np.int64)
    b=np.array([[1,0],[0,2],[0,2],[0,1]],dtype=np.int64)
    g=[x.T@x for x in (a,b)]
    z=[matrix(x+np.eye(2,dtype=np.int64)) for x in g]
    determinants=[int(x.det()) for x in z]
    l=[]
    for x in z:
        p,d=x.inv_den(method="rref")
        l.append(Fraction(int(p.to_list()[1][1]),int(d)))
    assert determinants==[36,20] and l==[Fraction(1,6),Fraction(1,10)]
    assert all(int(np.trace(q))==10 and design.modular_rank(q)==2 for q in g)
    return {"equal_gram_trace":10,"nonzero_rows_per_arm":4,"matrix_ranks":[2,2],
            "positive_ridge_one_determinants":determinants,
            "directional_e2_leverage":[fraction_report(i) for i in l],
            "largest_determinant_arm":"A","lowest_directional_leverage_arm":"B"}


def exact_system(rows,invert):
    cap=rows.shape[1]
    rank=design.modular_rank(rows)
    design.require(rank==cap,"E423 exact full rank condition failed")
    divisor=len(rows)*design.FEATURE_SCALE**4
    # Gρ = A / (100*divisor), so the fixed divisor cancels in determinant ranks.
    A=RHO_DEN*(rows.T@rows)+divisor*np.eye(cap,dtype=np.int64)
    z=matrix(A)
    determinant=int(z.det())
    design.require(determinant>0,"E423 SPD determinant has invalid sign")
    if not invert:
        return determinant,None,rank
    q,d=z.inv_den(method="rref")
    d=int(d)
    exact=q.to_list()
    product=z.matmul(q).to_list()
    expected=[[d if i==j else 0 for j in range(cap)] for i in range(cap)]
    design.require(product==expected and d!=0,"E423 integer exact inverse certificate failed")
    return determinant,(exact,d,RHO_DEN*divisor),rank


def external_prior(inv,w):
    numerator,d,scaling=inv
    value=sum(int(numerator[i][i])*int(x) for i,x in enumerate(w))
    return Fraction(scaling*value,d*int(w.sum()))


def empirical_prior(inv,contrast):
    numerator,d,s=inv
    H=contrast.T@contrast
    n=len(numerator)
    design.require(H.shape==(n,n) and int(np.trace(H))>0,"E423 held empirical contrast energy")
    total=sum(int(H[i,j])*int(numerator[j][i]) for i,j in product(range(n),repeat=2))
    return Fraction(s*total,d*int(np.trace(H)))


def roles(spec):
    n=min(4,len(schedule.offsets(spec)))
    return ("weighted","logdet",*(f"uniform{i}" for i in range(n)))


def independently_uniform(spec,seed):
    choices=schedule.offsets(spec)
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([423199,seed])))
    return tuple(choices[i] for i in rng.choice(len(choices),size=min(4,len(choices)),replace=False))


def select(seed,spec):
    Q,K=schedule.vertices(seed,spec)
    block=schedule.fit_design_blocks(Q,K,spec)
    packed={}
    inverses={}
    runtime={}
    scores={}
    w=kappa(spec.half)
    for a,choices in block.items():
        signs={}
        clocks=[]
        total={}
        for off,X in choices.items():
            start=perf_counter()
            det,inv,rank=exact_system(X,invert=a==TARGET_DIRECTION)
            pivot=perf_counter()-start
            diag={"regularized_integer_determinant":det,"exact_rank":rank,
                  "block_integer_array_sha256":design.pin(X)}
            lever=None
            if inv is not None:
                lever=external_prior(inv,w)
                design.require(lever>0,"E423 nonpositive directional leverage")
                inverses[off]=inv
                diag.update({"exact_external_unit_trace_leverage":fraction_report(lever),
                             "exact_inverse_equations_checked":True})
            signs[off]=(det,lever)
            total[str(off)]=diag
            clocks.append(pivot)
        runtime[str(a)]=clocks
        packed[str(a)]=total
        scores[a]=signs
    logdet=tuple(min(s,key=lambda x:(-s[x][0],x)) for s in scores.values())
    best=min(scores[TARGET_DIRECTION],key=lambda x:(scores[TARGET_DIRECTION][x][1],x))
    targets=(best,logdet[0],*independently_uniform(spec,seed))
    arms=dict(zip(roles(spec),[(x,logdet[1]) for x in targets],strict=True))
    ledger={}
    for name,choice in arms.items():
        fields=schedule.validate_table(Q,K,spec,choice)
        ledger[name]={**fields,"selected_offset_pair_starts":list(choice),
            "target_direction_external_leverage":fraction_report(scores[0][choice[0]][1]),
            "target_direction_logdet":schedule.measure_score(block[0][choice[0]])}
    receipt={"q_sha256":design.pin(Q),"k_sha256":design.pin(K),"targeted_type":0,"untreated_type":1,
             "selection_seen_teachers_or_signs":False,"selection_seen_validation_or_held_rows":False,
             "all_offset_candidates":packed,"arm_layouts":ledger,
             "weighted_and_logdet_target_choices_differ":best!=logdet[0],
             "all_arms_identical_reverse_direction_schedule":True,
             "exact_nonnegative_target_leverage_improvement":scores[0][best][1]<=scores[0][logdet[0]][1]}
    return (Q,K),arms,inverses,receipt,runtime


def target_rows(ordinary,codes,shifted=False,side=0):
    row=ordinary.cases[ordinary.cases[:,0]==side]
    a,i,b,j,l=row.T
    q=codes.query[a,i].copy()
    left,right=(codes.key[b,t].copy() for t in (j,l))
    h=codes.spec.half
    choose=scales(h)
    if shifted:
        design.require(side==0,"E423 primary shift in wrong direction")
        q[:,:h]*=choose
        left[:,h:]*=choose
        right[:,h:]*=choose
    f,g=codes.factors
    margin=((q@f)*((left-right)@g)).sum(axis=-1)
    action=np.r_[np.ones(h,dtype=np.int64),-np.ones(h,dtype=np.int64)]
    W=(action[:,None]*f)@(action[:,None]*g).T
    reverse=((q@W)*(left-right)).sum(axis=-1)
    design.require(np.all(margin!=0) and np.all(a!=b) and np.array_equal(reverse,-margin),
                   "E423 target held underlying strict cross geometry or gauge")
    return design.Panel(q,left,right,a*codes.spec.vertices+i,row,margin)
