"""Exact independent enumeration of majority, coalition and tolerance effects."""
from fractions import Fraction as F
from itertools import combinations, product
import json


def subsets(values):
    values=tuple(values)
    return [items for size in range(len(values)+1) for items in combinations(values,size)]


def polynomial(x,y,z):
    return (x+y+z-x*y*z)/2


def majority_curve(sign, coalitions):
    outputs={}
    for group in coalitions:
        sent=[F(-sign if j in group else sign) for j in range(3)]
        chosen=polynomial(*sent)
        assert chosen==sorted(sent)[1]
        outputs[group]=chosen
    return outputs


def mobius(table, coalition):
    return sum((-1)**(len(coalition)-len(piece))*table[piece] for piece in subsets(coalition))


def uniform_exact(sign,group,m1,m2):
    # Weighted-sum implementations use an explicitly silent value and three typed basis vectors.
    source,dead=(F(sign),F(0))
    raw=sum(weight*x for weight,x in zip([m1,m1],[source,dead]))/(2*m1)
    carry=2*raw
    vectors=[tuple(((-carry if i in group else carry) if i==j else F(0)) for j in range(3)) for i in range(3)]
    weighted_average = [sum(m2*v[j] for v in vectors)/(3*m2) for j in range(3)]
    return polynomial(*(3*x for x in weighted_average))


def main():
    groups=subsets(range(3))
    controlled=uniform=queries=mixtures=0
    for sign in (-1,1):
        table=majority_curve(sign,groups)
        assert [table[group] for group in groups] == [F(sign)]*4+[F(-sign)]*4
        for group in groups:
            assert table[group]==sum(mobius(table,q) for q in subsets(group))
            select=len(group)
            coeff=(F(sign),F(0),-2*F(sign),4*F(sign))[select]
            assert mobius(table,group)==coeff
            controlled+=1
            for a,b in product((F(1,13),F(2,9),F(4)),repeat=2):
                assert uniform_exact(sign,group,a,b)==table[group]
                uniform+=1
            for orientation in (-1,1):
                assert orientation*table[group]==orientation*sign*(1 if len(group)<2 else -1)
                queries+=1
            for alpha in (F(0),F(1,4),F(1,2),F(3,4),F(1)):
                actual=alpha*sign+(1-alpha)*table[group]
                assert sign*actual==(1 if len(group)<2 else 2*alpha-1)
                if len(group)>=2:
                    assert (sign*actual<0)==(alpha<F(1,2))
                mixtures+=1

    large=0
    for m,sign in product(range(9),(-1,1)):
        k=2*m+1
        for j in range(k+1):
            total=sum([-sign]*j+[sign]*(k-j))
            assert (1 if total>0 else -1) == (sign if j<=m else -sign)
            large+=1

    broad=0
    for a,b,c,d in product((F(-5,3),F(-1,4),F(0),F(1,2),F(3,2)),repeat=4):
        p0,p1,joint=abs(b-a),abs(c-a),abs(d-a)
        assert joint-p0-p1<=abs(d-b-c+a)
        broad+=1
    sharp=0
    for e1,e2,leftover in product((F(0),F(1,16),F(3,7),F(2)),repeat=3):
        delta=e1+e2+leftover
        assert abs(delta-e1-e2)==delta-e1-e2==leftover
        sharp+=1
    print(json.dumps({"generated_only":True,"world_coalitions":controlled,"uniform_typed_attention_cases":uniform,
                      "complementary_query_views":queries,"direct_mixture_cases":mixtures,
                      "odd_relay_aggregate_cases":large,"arbitrary_pair_tolerance_checks":broad,
                      "sharp_tolerance_witnesses":sharp},sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()
