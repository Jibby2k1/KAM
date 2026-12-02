"""Exact generated checks for positive endpoint scales inside one score pair."""
from fractions import Fraction as F
from itertools import product
import json
from random import Random


def raw_order(s):
    return tuple(sorted(range(len(s)),key=lambda i:(-s[i],i)))


def margins(x,y,pairs):
    return tuple((x[i]-x[j],y[j]-y[i]) for i,j in pairs)


def interval(q):
    zero=all(a or 0<b for a,b in q)
    lower=max([F(0)]+[-b/a for a,b in q if a>0])
    upper=min([-b/a for a,b in q if a<0],default=None)
    return bool(zero),lower,upper


def covers(value,r):
    okay,lo,hi=value
    return okay and lo<r and (hi is None or r<hi)


def direct(x,y,pairs,r):
    left=tuple(r*a for a in x)
    assert raw_order(left)==raw_order(x)
    assert all((left[i]==left[j])==(x[i]==x[j]) for i,j in product(range(len(x)),repeat=2))
    center=tuple((a+b)/2 for a,b in zip(left,y,strict=True))
    corrected_l=tuple(a-c for a,c in zip(left,center,strict=True))
    corrected_r=tuple(b-c for b,c in zip(y,center,strict=True))
    desire=all(corrected_l[i]>corrected_l[j] and corrected_r[j]>corrected_r[i] for i,j in pairs)
    expected=all(r*a+b>0 for a,b in margins(x,y,pairs))
    assert desire==expected
    return desire


def cells_of_positive_line(q):
    critical=sorted({F(0)}|{-b/a for a,b in q if a and 0< -b/a})
    mids=tuple((a+b)/2 for a,b in zip(critical[:-1],critical[1:],strict=True))
    return tuple(critical[1:])+mids+(critical[-1]+1,)


def run():
    a,b=tuple(map(F,(1,-2,0))),tuple(map(F,(2,-1,0)))
    cap=((0,2),(1,2))
    v=margins(a,b,cap)
    assert v==((1,-2),(-2,1))
    obstruct=interval(v)
    assert obstruct==(True,F(2),F(1,2))
    assert covers(interval(v[:1]),F(3)) and covers(interval(v[1:]),F(1,4))
    assert not any(direct(a,b,cap,r) for r in cells_of_positive_line(v))
    alt=tuple(map(F,('3','-1/2','0')))
    assert raw_order(a)==raw_order(alt) and direct(alt,b,cap,F(1))
    tied_x,tied_y=tuple(map(F,(0,0))),tuple(map(F,(0,1)))
    assert margins(tied_x,tied_y,((0,1),))==((0,1),)
    assert all(direct(tied_x,tied_y,((0,1),),r) for r in (F(1,1000),F(1),F(1000)))
    assert all(not direct(tied_x,tied_x,((0,1),),r) for r in (F(1,1000),F(1),F(1000)))
    rng=Random(498991)
    n,points,uniform,tie_free=0,0,0,0
    for width in (2,3,5,8):
        for _ in range(200):
            values=[tuple(F(rng.randrange(-12,13),rng.choice((1,2,4,8))) for z in range(width)) for _ in range(2)]
            left=list(range((width+1)//2))
            right=list(range((width+1)//2,width))
            rset=list(product(left,right))
            qr=margins(*values,rset)
            exact=interval(qr)
            rs=cells_of_positive_line(qr)
            status=[direct(*values,rset,r) for r in rs]
            assert status==[covers(exact,r) for r in rs]
            assert any(status)==(exact[0] and (exact[2] is None or exact[1]<exact[2]))
            ordinal=all(0<=a and 0<=b and (a or b) for a,b in qr)
            assert all(status)==ordinal
            if all(a and b for a,b in qr):
                tie_free+=1
                assert ordinal==all(a>0 and b>0 for a,b in qr)
            if exact[0] and (exact[2] is None or exact[1]<exact[2]):
                r=exact[1]+1 if exact[2] is None else (exact[1]+exact[2])/2
                assert direct(*values,rset,r)
            for l,u in ((F(9,10),F(11,10)),(F(1,2),F(2))):
                protected=direct(*values,rset,l) and direct(*values,rset,u)
                interior=tuple(r for r in rs if l<r<u)
                assert protected==all(direct(*values,rset,r) for r in (l,u,*interior))
            uniform+=int(ordinal)
            n+=1
            points+=len(rs)
    return {'study':'kam-e498-generated-endpoint-rescale-direction-v1','native_scores_or_labels_opened':False,
            'generated_pairs_verified':n,'exact_boundary_and_open_cell_trials':points,'tie_free_generated_pairs':tie_free,
            'uniform_successful_generated_pairs':uniform,'shared_key_margins':[[str(a),str(b)] for a,b in v],
            'joint_cutoffs_incompatible':[str(x) for x in obstruct[1:]],'separate_feasible_witness_ratios':['3','1/4'],
            'same_ordinal_realization_restores_joint_oracle':True,'single_side_tie_uniform_and_double_tie_impossible':True,
            'positive_scale_native_rank_and_tie_parity':True,'fixed_bands_robust_iff_both_endpoints_pass':True}


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
