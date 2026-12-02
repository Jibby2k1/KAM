"""Exact generated rational verification of E497 geometry and a sharp 2D case."""
from fractions import Fraction as F
from itertools import product
import json


def dot(x, y):
    return sum(u*v for u,v in zip(x,y,strict=True))


def plus(x, y):
    return tuple(u+v for u,v in zip(x,y,strict=True))


def sub(x, y):
    return tuple(u-v for u,v in zip(x,y,strict=True))


def scaled(t, xs):
    return tuple(t*x for x in xs)


def sq(x):
    return dot(x, x)


def completion_checks():
    values = (F(-2),F(-1,3),F(0),F(1,2),F(3))
    terms = list(product(values,repeat=2))
    radii = (F(1,10),F(1),F(3,2))
    n=0
    for x,y,g in product(terms,repeat=3):
        for mu in radii:
            left=dot(g,sub(y,x))+mu/2*sq(sub(y,x))
            t=sub(x,scaled(1/mu,g))
            assert left == -sq(g)/(2*mu)+mu/2*sq(sub(y,t))
            n+=1
    return n


def rank_one_fixture():
    mu=F(1,10)
    t=(F(3),F(0),F(0),F(1))
    x=(F(29,10),F(0),F(0),F(11,10))
    g=scaled(mu,sub(x,t))
    assert sub(x,scaled(1/mu,g)) == t
    def quadratic(r):
        return mu/2*sq(sub(r,t))
    exact_lower=quadratic(x)-sq(g)/(2*mu)+mu/2
    values = (F(-2),F(-1,3),F(0),F(1),F(2))
    for a,b in product(product(values,repeat=2),repeat=2):
        R=(a[0]*b[0],a[0]*b[1],a[1]*b[0],a[1]*b[1])
        # A kernel vector independently bounds distance without a numerical SVD.
        v=(-b[1],b[0]) if any(b) else (F(1),F(0))
        def mul(A): return (dot(A[:2],v),dot(A[2:],v))
        assert mul(R)==(0,0)
        assert sq(mul(sub(t,R)))==sq(mul(t))>=sq(v)>0
        assert sq(sub(t,R))*sq(v)>=sq(mul(sub(t,R)))
        assert quadratic(R)>=exact_lower
    assert exact_lower == F(1,20) == quadratic((F(3),F(0),F(0),F(0)))
    return len(values)**4,str(exact_lower)


def fibers():
    observed = (F(1),F(0))
    held=(F(1),F(1))
    p=(F(1),F(0))
    opposite=(F(1),F(-2))
    def loss(y, mu):
        return (dot(observed,y)-2)**2/2+mu/2*sq(y)
    assert dot(observed,p)==dot(observed,opposite)==1
    assert dot(held,p)==1 and dot(held,opposite)==-1
    assert loss(p,F(1))==1 and loss(opposite,F(1))==3
    assert loss(p,F(0))==loss(opposite,F(0))
    n=0
    for s,t,mu in product((F(-3),F(0),F(1,2),F(2)),(F(-7),F(-2),F(0),F(5)),(F(1,10),F(1),F(2))):
        p2=(s,F(0))
        x=(s,t)
        assert dot(observed,p2)==dot(observed,x)
        assert loss(x,mu)-loss(p2,mu)==mu/2*sq(sub(x,p2))
        total_gradient=(s-2+mu*s,mu*t)
        assert sq(sub(x,p2)) <= sq(total_gradient)/mu**2
        n+=1
    return n


def main():
    rank_n,bound=rank_one_fixture()
    receipt={'study':'kam-e497-directional-ridge-generated-exact-v1',
             'finite_exact_rational_completions':completion_checks(),
             'rank_one_quadratic_witnesses':rank_n,'rank_one_bound_attained':bound,
             'finite_exact_observation_fibers':fibers(),'witness_observed_score_both':1,
             'witness_held_scores':[1,-1],'witness_positive_ridge_objectives':[1,3],
             'native_inputs_opened':0}
    print(json.dumps(receipt,sort_keys=True,indent=2))


if __name__=='__main__':
    main()
