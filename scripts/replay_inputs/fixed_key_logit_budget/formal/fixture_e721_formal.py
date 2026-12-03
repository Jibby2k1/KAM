"""Independent rational support and witness checks over exact finite factor boxes."""
from fractions import Fraction as Q
from itertools import product
import json
import random


def numerator(c, r):
    return sum(x*y for x,y in zip(c,r,strict=True))


def f_write(w,r,y):
    b=[a*x for a,x in zip(w,r,strict=True)]
    return sum(a*z for a,z in zip(b,y,strict=True))/sum(b)


def tests():
    rng=random.Random(721171)
    samples=0
    for _ in range(256):
        n=rng.randrange(2,9)
        w=[Q(rng.randrange(1,12),rng.randrange(1,13)) for _ in range(n)]
        y=[Q(rng.randrange(-17,18),rng.randrange(1,11)) for _ in range(n)]
        t=Q(rng.randrange(-17,18),rng.randrange(1,11))
        rhi=Q(rng.randrange(1,16))
        c=[a*(z-t) for a,z in zip(w,y,strict=True)]
        corners=tuple(product((Q(1),rhi),repeat=n))
        oracle=max(numerator(c,v) for v in corners)
        closed=sum(x*rhi if x>0 else x for x in c)
        assert oracle==closed
        assert all(f_write(w,r,y)<t for r in corners)==(oracle<0)
        for _ in range(4):
            r=[1+Q(rng.randrange(0,17),16)*(rhi-1) for _ in range(n)]
            assert numerator(c,r)<=oracle
            assert f_write(w,r,y)-t==numerator(c,r)/sum(a*b for a,b in zip(w,r,strict=True))
            assert f_write(w,[Q(17)*x for x in r],y)==f_write(w,r,y)
            samples+=1
    return 256,samples


def boundary():
    w=(Q(1),Q(1))
    r=(Q(1),Q(2))
    y=(Q(0),Q(1))
    assert f_write(w,r,y)==Q(2,3) and f_write(w,(Q(1),Q(1)),y)==Q(1,2)
    bound={}
    for target in [Q(5,8),Q(2,3),Q(3,4)]:
        c=[a*(z-target) for a,z in zip(w,y,strict=True)]
        value=max(numerator(c,rs) for rs in product((1,2),repeat=2))
        bound[str(target)]=str(value)
    assert bound=={"5/8":"1/8","2/3":"0","3/4":"-1/4"}
    return bound


def coordinate_tolerance():
    a=(Q(2),Q(-1))
    target=(Q(3,4),Q(1,4))
    y=((Q(0),Q(1)),(Q(1),Q(0)))
    margin=Q(1,16)
    threshold=numerator(a,target)-margin*sum(map(abs,a))
    payoff=[numerator(a,row) for row in y]
    coeff=[z-threshold for z in payoff]
    signed=max(numerator(coeff,v) for v in product((1,2),repeat=2))
    assert threshold==Q(17,16) and signed==Q(-3,16)
    assert all(any(abs(f_write([1,1],r,[row[c] for row in y])-target[c])>margin for c in range(2))
               for r in product((1,2),repeat=2))
    return {"tolerance":str(margin),"witness_threshold":str(threshold),"signed_cube_support":str(signed)}


cases,samples=tests()
print(json.dumps({
    "study":"kam-e721-score-cube-lean-v1","exact_box_vertex_cases":cases,"exact_interior_factor_cases":samples,
    "two_key_threshold_supports":boundary(),"coordinate_tolerance_exclusion":coordinate_tolerance()
},sort_keys=True,indent=2))
