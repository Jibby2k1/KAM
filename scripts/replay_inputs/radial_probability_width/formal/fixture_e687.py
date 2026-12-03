"""Independent rational rank, metric-circle, and key-order fixtures."""
from fractions import Fraction as Q
from itertools import product
import json
import random


def transpose(matrix):
    return list(map(list,zip(*matrix,strict=True)))



def sub(a,b):
    return [x-y for x,y in zip(a,b,strict=True)]


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def matmul(a,b):
    cols=transpose(b)
    return [[dot(row,col) for col in cols] for row in a]


def mapply(m,x):
    return [dot(row,x) for row in m]


def energy(m,x):
    return dot(x,mapply(m,x))


def radial(m,q,k):
    return -energy(m,sub(q,k))/2


def rank(matrix):
    a=[list(map(Q,row)) for row in matrix]
    r=0
    for j in range(len(a[0])):
        pivot=next((i for i in range(r,len(a)) if a[i][j]),None)
        if pivot is None:
            continue
        a[r],a[pivot]=a[pivot],a[r]
        leading=a[r][j]
        a[r]=[v/leading for v in a[r]]
        for i in range(r+1,len(a)):
            scale=a[i][j]
            if scale:
                a[i]=[x-scale*y for x,y in zip(a[i],a[r],strict=True)]
        r+=1
    return r


def determinant_three(a):
    return (a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1])
            -a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0])
            +a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0]))


def matrix_record(a):
    return [[str(v) for v in row] for row in a]


def verify(m,queries,keys):
    pivot,*others=keys
    q_aug=[list(q)+[Q(1)] for q in queries]
    diffs=[sub(key,pivot) for key in others]
    e=[energy(m,k)-energy(m,pivot) for k in others]
    key_aug=transpose([mapply(m,d)+[-value/2] for d,value in zip(diffs,e,strict=True)])
    direct=[[radial(m,q,key)-radial(m,q,pivot) for key in others] for q in queries]
    assert direct==matmul(q_aug,key_aug)
    key_diff=transpose(diffs)
    raw_aug=key_diff+[e]
    row_in_span=rank(raw_aug)==rank(key_diff)
    full=(rank(q_aug)==3 and rank(key_diff)==2 and not row_in_span)
    assert (rank(direct)==3)==full
    # The full visible rectangle implies gauge cancellation on every pair.
    # Other visible keys can change the common normalizer without changing differences.
    for i,q in enumerate(queries):
        g=Q(19*i-2,7)
        for j,k in enumerate(others):
            b_j,b_ref=Q(i-4*j,11),Q(17*i,9)
            at=Q(3,7)*radial(m,q,k)+g+b_j
            ref=Q(3,7)*radial(m,q,pivot)+g+b_ref
            assert at-ref-(b_j-b_ref)==Q(3,7)*direct[i][j]
    return direct,full,row_in_span


def main():
    q=lambda *v:list(map(Q,v))
    p=[q(1,0),q(-1,0),q(0,1),q(0,-1)]
    m=[q(1,0),q(0,2)]
    direct,full,sphere=verify(m,p[:3],p)
    assert full and not sphere and determinant_three(direct)==-8
    ties=0
    for x,i,j in product(p[:3],p,p):
        d=dot(x,mapply(m,i))-dot(x,mapply(m,j))
        rd=radial(m,x,i)-radial(m,x,j)
        assert (d>0,d==0,d<0)==(rd>0,rd==0,rd<0)
        ties+=d==0
    for i in range(len(p)):
        rotated=p[i:]+p[:i]
        assert verify(m,p[:3],rotated)[1]
    identity=[q(1,0),q(0,1)]
    assert verify(identity,p[:3],p)[2]
    assert rank(verify(identity,p[:3],p)[0])==2
    assert rank(verify(m,[p[0],p[1],p[0]],p)[0])==2
    center=q(0,Q(1,4))
    squared=[energy(m,sub(k,center)) for k in p[:3]]
    assert squared==[Q(9,8)]*3 and verify(m,p[:3],p[:3])[2]
    ranks={}
    tot_positive=0
    rng=random.Random(687019)
    pool=p+[q(Q(3,5),Q(4,5)),q(Q(-3,5),Q(4,5)),q(Q(5,13),Q(-12,13)),q(2,-1)]
    for _ in range(512):
        a,d=rng.randrange(1,8),rng.randrange(1,8)
        b=rng.choice([x for x in range(-4,5) if a*d>x*x])
        metric=[q(a,b),q(b,d)]
        queries=rng.choices(pool,k=3)
        keys=rng.choices(pool,k=4)
        values,positive,_=verify(metric,queries,keys)
        level=str(rank(values))
        ranks[level]=ranks.get(level,0)+1
        tot_positive+=positive
    assert set(ranks)=={'0','1','2','3'} and tot_positive==ranks['3']
    print(json.dumps({'witness':{'anchored_scores':matrix_record(direct),'determinant':'-8','rank':3,
                                 'all_48_order_or_tie_comparisons_match':True,'ordered_ties_including_diagonal':ties,
                                 'all_four_anchors_preserve_rank':True},
                      'negative_controls':{'isotropic_rank':2,'dependent_queries_rank':2,
                                           'three_key_common_metric_center':['0','1/4'],'squared_radius':'9/8'},
                      'generated_spd_rectangles':512,'rank_histogram':ranks,
                      'known_bias_and_row_gauge_exact_on_all_rectangles':True},sort_keys=True))


if __name__=='__main__':
    main()
