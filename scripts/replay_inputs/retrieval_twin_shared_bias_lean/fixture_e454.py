"""Independent exact rational and exhaustive scaled-integer tests."""
from fractions import Fraction as F
from itertools import product
from json import dumps


def dot(a,b):
    assert len(a)==len(b)
    return sum(x*y for x,y in zip(a,b))


def worst_directed(first, second, shift, pairs):
    return min(min(first[i]+shift[i]-first[j]-shift[j], second[j]+shift[j]-second[i]-shift[i])
               for i,j in pairs)


def grid():
    # Scores are doubled so that this exact grid includes every midpoint.
    first_scores=list(product((-2,0,2),repeat=3))
    grid_biases=list(product(range(-2,3),repeat=3))
    role_splits=[]
    for choices in product(range(3),repeat=3):
        a=[i for i,choice in enumerate(choices) if choice==1]
        b=[i for i,choice in enumerate(choices) if choice==2]
        if a and b:
            role_splits.append((a,b,list(product(a,b))))
    totals={"negative":0,"tied":0,"positive":0}
    for first,second in product(first_scores,repeat=2):
        d=[first[j]-second[j] for j in range(3)]
        midpoint=[-(first[j]+second[j])//2 for j in range(3)]
        for a,b,pairs in role_splits:
            # Independent optimization by finite enumeration, without deriving any directional signs.
            grid_optimum=max(worst_directed(first,second,shift,pairs) for shift in grid_biases)
            predicted=min(d[i] for i in a)-max(d[j] for j in b)
            assert grid_optimum*2==predicted
            assert grid_optimum==worst_directed(first,second,midpoint,pairs)
            assert all(first[i]+midpoint[i]-first[j]-midpoint[j]==second[j]+midpoint[j]-second[i]-midpoint[i]
                       for i,j in pairs)
            totals["positive" if predicted>0 else "negative" if predicted<0 else "tied"]+=1
    return totals


def fixture():
    exact=grid()
    # Positive directional gap with an initially incorrect second margin.
    first=(F(7,3),F(4,3))
    second=(F(5,3),F(4,3))
    mid=tuple(-(x+y)/2 for x,y in zip(first,second))
    assert worst_directed(first,second,(F(0),F(0)),[(0,1)])==F(-1,3)
    assert worst_directed(first,second,mid,[(0,1)])==F(1,3)
    # At the boundary, perturb either common key offset and exactly one margin turns negative.
    first=(F(1,3),F(-1,3))
    second=(F(2,3),F(0))
    mid=tuple(-(x+y)/2 for x,y in zip(first,second))
    assert worst_directed(first,second,mid,[(0,1)])==0
    for delta in (F(-1,7),F(1,7)):
        assert worst_directed(first,second,(mid[0]+delta,mid[1]),[(0,1)])==-abs(delta)
    # A unit Frobenius example independently witnesses the checked unit operator result in R².
    q,k=(3,4),(5,12)
    rank_one=[[F(a*b,65) for b in k] for a in q]
    assert sum(x*x for row in rank_one for x in row)==1
    assert rank_one[0][0]*rank_one[1][1]==rank_one[0][1]*rank_one[1][0]
    assert dot(q,[dot(row,k) for row in rank_one])==65
    return {"study":"kam-e454-generated-exact-twin-bias-fixture-v1","score_field_pairs":729,
            "biases_each":125,"disjoint_nonempty_cross_product_rosters":12,"roster_cases":exact,
            "fused_bias_requires_no_pair_specific_edges":True,"exact_fraction_tie_and_repair":True,
            "rational_rank_one_attains_operator_bound":True}


if __name__=='__main__':
    print(dumps(fixture(),sort_keys=True,separators=(',',':')))
