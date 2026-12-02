"""Independent generated rational check for E360 vector geometry."""
from fractions import Fraction as F
from itertools import product
import json
from math import isqrt
from random import Random


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def square(a):
    return dot(a,a)


def scale(t,x):
    return tuple(t*i for i in x)


def vector(a,b,sign=1):
    return tuple(x+sign*y for x,y in zip(a,b))


def det(a,b):
    return a[0]*b[1]-a[1]*b[0]


def real_norm_for_exact_square(z):
    sq = F(square(z))
    p, q = isqrt(sq.numerator), isqrt(sq.denominator)
    assert p*p == sq.numerator and q*q == sq.denominator
    return F(p,q)


def unit(t):
    return (F(1-t*t,1+t*t), F(2*t,1+t*t))


def geometry(g,v,r,q):
    # Both vector norms are supplied exactly by the unit-vector construction.
    assert r > 0 and q >= 0 and square(g)==r*r and square(v)==q*q
    a = min(F(1),r/(2*q)) if q else F(1)
    displacement = scale(a,v)
    p,m = vector(g,displacement),vector(g,displacement,-1)
    assert 0 < a <= 1 and square(displacement)<=r*r/4
    for w in (p,m):
        # Norms and scales are positive, so their squared inequalities are exact.
        n2 = square(w)
        assert 0 < r*r/4 <= n2 <= 9*r*r/4
        scale_squared = r*r/n2
        assert F(4,9) <= scale_squared <= 4
        assert scale_squared * n2 == r*r
    return a,p,m


def collinear_fixture():
    checks = 0
    for r in (F(1,10), F(1), F(12), F(31,7)):
        for u in (unit(F(-1,2)),unit(F(0)),unit(F(4,3))):
            g = scale(r,u)
            for v,sign in ((g,1),(scale(-1,g),-1)):
                a,p,m=geometry(g,v,r,r)
                assert a==F(1,2)
                rp,rm=real_norm_for_exact_square(p),real_norm_for_exact_square(m)
                assert (rp,rm)==(r*(1+sign*F(1,2)),r*(1-sign*F(1,2)))
                assert (r/rp,r/rm)==((F(2,3),F(2)) if sign>0 else (F(2),F(2,3)))
                assert scale(r/rp,p)==scale(r/rm,m)==g
                checks+=1
    return checks


def orthogonal_fixture():
    g,v=(F(12),F(0)),(F(0),F(5))
    a,p,m=geometry(g,v,F(12),F(5))
    assert a==1 and dot(g,v)==0
    q,d=F(12)/real_norm_for_exact_square(p),F(12)/real_norm_for_exact_square(m)
    assert q==d==F(12,13)
    pn,mn=scale(q,p),scale(d,m)
    assert pn==(F(144,13),F(60,13)) and mn==(F(144,13),F(-60,13))
    mag=real_norm_for_exact_square(vector(pn,mn,-1))
    assert mag==2*q*a*F(5)==F(120,13)
    assert mag/F(12)==F(10,13)

    # At the exact cap, the squared relative gap is 4/5 even if the norm irrational.
    g,v=(F(1),F(0)),(F(0),F(5))
    a,p,m=geometry(g,v,F(1),F(5))
    assert a==F(1,10) and square(p)==square(m)==F(5,4)
    assert square(vector(p,m,-1))/square(p)==F(4,5)

    # A nonzero orthogonal direction alone cannot certify the registered 2% floor.
    tiny=F(1,1000)
    a,p,m=geometry(g,(F(0),tiny),F(1),tiny)
    small_sq=square(vector(p,m,-1))/square(p)
    assert 0<small_sq<F(1,50)**2
    return (10,13),(4,5)


def general_geometry():
    rng=Random(360151)
    zero, hard, soft, equal, norms, coincident=0,0,0,0,0,0
    for index in range(1536):
        x,y=(F(rng.randint(-15,15),rng.randint(1,13)) for _ in range(2))
        r=F(rng.randint(1,20),rng.randint(1,8))
        q=(F(0) if index%8==0 else r/2 if index%8==1
              else r/10 if index%8==2 else 2*r if index%8==3 else F(rng.randint(1,25),rng.randint(1,12)))
        base=unit(x)
        cross=(base if index%4==1 else scale(-1,base) if index%4==2 else unit(y))
        g,v=scale(r,base),scale(q,cross)
        a,p,m=geometry(g,v,r,q)
        if q==0:
            assert a==1 and p==m==g
            zero+=1
        elif q==r/2:
            assert a==1 and square(scale(a,v))==r*r/4
            equal+=1
        elif q>r/2:
            assert a<1 and square(scale(a,v))==r*r/4
            hard+=1
        else:
            assert a==1 and square(scale(a,v))<r*r/4
            soft+=1
        same_positive_ray = det(p,m)==0 and dot(p,m)>0
        assert same_positive_ray == (det(g,v)==0)
        coincident += same_positive_ray
        norms += 2
    return {"generated_vector_pairs":1536,"exact_squared_restored_norm_and_scale_checks":norms,
            "zero_cross_rows":zero,"active_cap_rows":hard,"interior_uncapped_rows":soft,
            "exact_cap_boundary_rows":equal,"collinear_and_coincident_rows":coincident}


def main():
    parallel=collinear_fixture()
    orth_gap,at_cap_gap_sq=orthogonal_fixture()
    result={**general_geometry(),"sharp_parallel_antiparallel_examples":parallel,
            "orthogonal_uncapped_relative_gap":orth_gap,"orthogonal_capped_relative_gap_squared":at_cap_gap_sq,
            "nonzero_orthogonal_below_two_percent_witness":True,"native_rows_used":0}
    print(json.dumps(result,sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()
