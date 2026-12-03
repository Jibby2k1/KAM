"""Independent exact rational controls for E707."""

from fractions import Fraction as Q
from itertools import product
import json
import random


def odd(f,x,u):
    return (f(x+u)-f(x-u))/2


def bend(f,x,u):
    return (f(x+u)+f(x-u))/2-f(x)


def exact_rays():
    rng=random.Random(707019)
    for _ in range(384):
        a,b,c,d=(Q(rng.randrange(-20,21),rng.randrange(1,13)) for _ in range(4))
        x,u=(Q(rng.randrange(-12,13),rng.randrange(1,15)) for _ in range(2))
        F=lambda t: a+b*t+c*t*t+d*t*t*t
        derivative=lambda t: b+2*c*t+3*d*t*t
        O,B=odd(F,x,u),bend(F,x,u)
        assert O==derivative(x)*u+d*u**3 and B==(c+3*d*x)*u*u
        L=2*abs(c)+6*abs(d)*(abs(x)+abs(u))
        assert abs(O-derivative(x)*u)<=L*u*u/2
        assert abs(B)<=L*u*u/2
        assert abs(O-derivative(x)*u)==abs(d)*abs(u)**3
        for e in (1,-1):
            assert F(x+e*u)-F(x)==e*O+B
    # A C1 function with 1-Lipschitz derivative saturates the first-order
    # constant. A separate quadratic attains the bend bound.
    k=lambda x:x*abs(x)/2
    quadratic=lambda x:x*x/2
    assert odd(k,Q(0),Q(1))==Q(1,2) and bend(k,Q(0),Q(1))==0
    assert odd(quadratic,Q(0),Q(1))==0 and bend(quadratic,Q(0),Q(1))==Q(1,2)
    return 384


def exact_represented_pairs():
    rng=random.Random(707027)
    for _ in range(256):
        x,p,n,u=(Q(rng.randrange(-24,25),rng.randrange(1,11)) for _ in range(4))
        m,d=(p+n)/2,(p-n)/2
        assert x+m+d==x+p and x+m-d==x+n
        F=lambda t:t*t*t+t*t-t
        D=lambda t:3*t*t+2*t-1
        odd_issued=(F(x+p)-F(x+n))/2
        bend_stock=(F(x+p)+F(x+n))/2-F(x)
        assert odd_issued==odd(F,x+m,d)
        assert bend_stock==bend(F,x+m,d)+F(x+m)-F(x)
        L=6*(max(abs(x+p),abs(x+n),abs(x),abs(x+m)))+2
        assert abs(odd_issued-D(x)*u)<=L*d*d/2+L*abs(m)*abs(d)+abs(D(x))*abs(d-u)
    return 256


def exact_probe_projections():
    rng=random.Random(707037)
    for _ in range(224):
        r=rng.randrange(0,9)
        vector=[Q(rng.randrange(-12,13),rng.randrange(1,8)) for _ in range(8)]
        error=[Q(rng.randrange(-8,9),16) for _ in range(r)]
        projected=vector[:r]
        measured=[g+n for g,n in zip(projected,error,strict=True)]
        error_square=sum((p-q)**2 for p,q in zip(projected,measured,strict=True))
        assert error_square==sum(x*x for x in error)<=Q(r,4)
        visible=sum(x*x for x in projected)
        hidden=sum(x*x for x in vector[r:])
        assert visible+hidden==sum(x*x for x in vector)
    return 224


def model_and_interactions():
    # X is the value-carrying key 0. The other fixed key is 1.
    stock=Q(1,2)
    favored=1/(1+Q(1,2))
    d=favored-stock
    assert d==Q(1,6)
    F=lambda x,y:Q(x)/64+y+x*x
    assert (F(d,0)-F(-d,0))/2==Q(1,384)
    assert (F(0,d)-F(0,-d))/2==Q(1,6)
    assert (F(d,0)+F(-d,0))/2==Q(1,36)
    even=lambda x,y:x*y
    cubic=lambda x,y:x*x*y
    for fun,z in product((even,cubic),((5,0),(0,5))):
        x,y=z
        assert fun(x,y)==fun(-x,-y)==0
    assert 3*3+4*4==25
    assert (even(3,4)+even(-3,-4))/2==12 and (even(3,4)-even(-3,-4))/2==0
    assert (cubic(3,4)+cubic(-3,-4))/2==0 and (cubic(3,4)-cubic(-3,-4))/2==36
    return {"fixed_radial_dose":"1/6","radial_odd":"1/384","equal_dose_probe_odd":"1/6",
            "radial_bend":"1/36","all_axis_exact_null_with_off_axis_bend":"12",
            "all_axis_exact_null_with_off_axis_odd":"36"}


if __name__=="__main__":
    print(json.dumps({"study":"kam-e707-suffix-write-response-v1","exact_rays":exact_rays(),
                      "exact_representation_pairs":exact_represented_pairs(),
                      "exact_probe_projections":exact_probe_projections(),
                      "examples":model_and_interactions(),"regularity_bound_controls":2},
                     sort_keys=True,indent=2,allow_nan=False))
