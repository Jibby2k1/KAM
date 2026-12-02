"""Check finite rational instances independently of Lean's matrix library."""
from fractions import Fraction as F
from itertools import product
import json
from random import Random


def mul(l, r):
    assert len(l[0]) == len(r)
    columns = tuple(zip(*r, strict=True))
    return tuple(tuple(sum(a * b for a, b in zip(row, col, strict=True)) for col in columns) for row in l)


def plus(l, r):
    return tuple(tuple(x+y for x,y in zip(a,b,strict=True)) for a,b in zip(l,r,strict=True))


def rank(matrix):
    a = [list(map(F, row)) for row in matrix]
    pivot = 0
    for j in range(len(a[0])):
        k = next((k for k in range(pivot, len(a)) if a[k][j]), None)
        if k is None:
            continue
        a[k],a[pivot] = a[pivot],a[k]
        a[pivot] = [v/a[pivot][j] for v in a[pivot]]
        for i in range(pivot+1,len(a)):
            a[i] = [x-a[i][j]*y for x,y in zip(a[i],a[pivot],strict=True)]
        pivot+=1
    return pivot


def identity(n, d=None):
    return tuple(tuple(int(i==j) for j in range(d if d is not None else n)) for i in range(n))


def main():
    r=Random(432031)

    def rand(n,d):
        return tuple(tuple(F(r.randint(-5,5),r.randint(1,5)) for _ in range(d)) for _ in range(n))

    checks=0
    for t, extra, w in product(range(1,6),range(1,4),range(1,6)):
        d=t+extra
        m,n=rand(t,extra),rand(w,d)
        q=tuple(a+b for a,b in zip(identity(t),m,strict=True))
        s=identity(d,t)
        l=rand(t,w)
        target=mul(l,n)
        assert mul(q,s)==identity(t)
        assert mul(mul(q,mul(s,l)),n)==target
        assert rank(target)<=min(rank(q),w)
        q_dependent=(*q,q[0])
        s_partial=tuple((*row,0) for row in s)
        witness=((1,*(0 for _ in range(t-1)),-1),)
        b_part=(*target,target[0])
        assert mul(witness,q_dependent)==((0,)*d,)
        assert mul(witness,b_part)==((0,)*d,)
        assert mul(mul(q_dependent,s_partial),b_part)==b_part
        w_bad=(*b_part[:-1],(b_part[-1][0]+1,*b_part[-1][1:]))
        assert mul(witness,w_bad)==((-1,*(0 for _ in range(d-1))),)
        checks+=1
    seen=((1,0,0),(0,1,0))
    novel=((0,0,1),)
    u=((0,),(0,),(1,))
    a,b=((1,0,0),),((-1,0,0),)
    difference=((2,),(0,),(0,))
    assert rank(seen)==2 and rank((*seen,*novel))==3
    assert mul(mul(seen,u),a)==mul(mul(seen,u),b)
    plus_gap=mul(plus(novel,mul(mul(novel,u),a)),difference)[0][0]
    minus_gap=mul(plus(novel,mul(mul(novel,u),b)),difference)[0][0]
    assert (plus_gap,minus_gap)==(2,-2)
    print(json.dumps({"fit_seed":432031,"right_inverse_and_width_checks":checks,
                      "partial_lift_and_left_null_checks":checks,"contradictory_dependent_targets":checks,
                      "two_seen_rows_rank":rank(seen),"rank_with_new_query":rank((*seen,*novel)),
                      "unseen_margin_witness":[plus_gap,minus_gap],"nominal_template_coefficients":17*384,
                      "nominal_factor_coefficients":2*384*16},sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()
