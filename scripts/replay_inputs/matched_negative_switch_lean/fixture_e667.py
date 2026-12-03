"""Independent rational dot, dyad, permutation, and logistic responsibility checks."""

from collections import Counter
from fractions import Fraction as Q
from itertools import permutations
import json


def outer(q,k):
    return tuple(tuple(a*b for b in k) for a in q)


def shape_matrix(rows,columns,function):
    return tuple(tuple(function(i,j) for j in range(columns)) for i in range(rows))


def delta(a,b):
    return tuple(x-y for x,y in zip(a,b,strict=True))


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def pair(a,b):
    return sum(dot(x,y) for x,y in zip(a,b,strict=True))


def one_hot(n,i):
    return tuple(int(c==i) for c in range(n))


def dense_logistic_grad(query,gold,rivals,assignment,stock_log2):
    """All baseline scores use integer log(2) units, so responsibility is rational."""
    n,m=len(query[0]),len(gold[0])
    entries=[[Q() for _ in range(m)] for _ in range(n)]
    for index,(q,g) in enumerate(zip(query,gold,strict=True)):
        d=delta(g,rivals[assignment[index]])
        z=outer(q,d)
        offset=pair(z,stock_log2)
        p=1/(1+Q(2)**offset)
        for i,jrow in enumerate(z):
            for j,value in enumerate(jrow):
                entries[i][j]-=p*value
    return tuple(tuple(row) for row in entries)


def difference(a,b):
    return tuple(delta(x,y) for x,y in zip(a,b,strict=True))


def rank(array):
    x=[list(row) for row in array]
    rows,columns=len(x),len(x[0])
    step=0
    for c in range(columns):
        pivot=next((i for i in range(step,rows) if x[i][c]),None)
        if pivot is None:
            continue
        x[step],x[pivot]=x[pivot],x[step]
        base=x[step]
        for i in range(step+1,rows):
            f=Q(x[i][c],base[c])
            x[i]=[a-f*b for a,b in zip(x[i],base,strict=True)]
        step+=1
    return step


def cycle_roots(p):
    rows=[]
    seen=set()
    for root in range(len(p)):
        if root in seen:
            continue
        c=root
        while c not in seen:
            rows.append((c,root))
            seen.add(c)
            c=p[c]
    return dict(rows)


def full_permutation_check():
    exact=0
    maximum=0
    for n in range(2,7):
        sequence=tuple(range(n))
        q=tuple(one_hot(n,i) for i in range(n))
        r=q
        g=tuple(tuple((i-j)**2+1 for j in sequence) for i in sequence)
        zero=shape_matrix(n,n,lambda i,j:0)
        original=dense_logistic_grad(q,g,r,sequence,zero)
        for switch in permutations(sequence):
            roots=cycle_roots(switch)
            alternate=dense_logistic_grad(q,g,r,switch,zero)
            observed=difference(original,alternate)
            rank_truth=n-len(set(roots.values()))
            assert rank(observed)==rank_truth
            assert observed==shape_matrix(n,n,lambda i,j:Q((i==j)-(switch[i]==j),2))
            assert Counter(r[i] for i in sequence)==Counter(r[j] for j in switch)
            anchored=shape_matrix(n,n,lambda a,b:
                sum(Q(q[i][a]-q[roots[i]][a],2)*(r[i][b]-r[switch[i]][b]) for i in sequence))
            assert anchored==observed
            exact+=1
            maximum=max(rank_truth,maximum)
    return exact,maximum


def structural_witness():
    q=((1,0),(0,1))
    g=((1,1),(-1,-1))
    r=q
    same=(0,1)
    swapped=(1,0)
    assert all(len(set(v))==2 for v in (q,g,r))
    assert Counter(r[i] for i in same)==Counter(r[i] for i in swapped)
    assert (*zip(q,g,tuple(r[i] for i in same),strict=True),)!=(*zip(q,g,tuple(r[i] for i in swapped),strict=True),)
    A=dense_logistic_grad(q,g,r,same,((0,0),(0,0)))
    B=dense_logistic_grad(q,g,r,swapped,((0,0),(0,0)))
    d=difference(A,B)
    held=outer((1,-1),(1,-1))
    assert rank(d)==1 and pair(A,held)==1 and pair(B,held)==-1
    orthogonal=outer((1,1),(1,-1))
    assert pair(d,orthogonal)==0
    T=dense_logistic_grad(q,g,r,same,((1,0),(0,0)))
    U=dense_logistic_grad(q,g,r,swapped,((1,0),(0,0)))
    D=difference(T,U)
    determinant=D[0][0]*D[1][1]-D[0][1]*D[1][0]
    assert determinant==Q(-1,12) and rank(D)==2
    rowmatched=((1,1),(2,2))
    matched_d=difference(dense_logistic_grad(q,g,r,same,rowmatched),
                         dense_logistic_grad(q,g,r,swapped,rowmatched))
    p=(Q(1,3),Q(64,65))
    # Row responsibilities differ (.333 vs 64/65) but agree across both rivals for each row.
    assert matched_d==outer((p[0],-p[1]),(1,-1))
    return {'zero_offset_rank':1,'aligned_gradient_crossings':[1,-1],
            'orthogonal_held_projection_zero':True,'same_stock_unequal_offset_delta_determinant':str(determinant),
            'unequal_offset_rank':2,'row_matched_nonzero_offsets_preserve_rank':rank(matched_d)}


if __name__=='__main__':
    count,max_rank=full_permutation_check()
    print(json.dumps({'scope':'independent exact generated arithmetic',
                      'rank_and_marginal_permutations':count,'largest_cycle_rank':max_rank,
                      **structural_witness()},sort_keys=True,separators=(',',':')))
