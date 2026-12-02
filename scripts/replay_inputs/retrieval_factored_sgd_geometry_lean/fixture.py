"""Independent exact-rational tests for simultaneous two-factor SGD."""
from fractions import Fraction as F
from itertools import product
import json
from random import Random


def transpose(a):
    return tuple(zip(*a,strict=True))


def mul(a,b):
    cols=transpose(b)
    return tuple(tuple(sum(x*y for x,y in zip(row,col,strict=True)) for col in cols) for row in a)


def add(a,b):
    return tuple(tuple(x+y for x,y in zip(row,col,strict=True)) for row,col in zip(a,b,strict=True))


def scale(s,a):
    return tuple(tuple(s*x for x in row) for row in a)


def minus(a,b):
    return add(a,scale(-1,b))


def dot(a,b):
    return sum(sum(x*y for x,y in zip(row,col,strict=True)) for row,col in zip(a,b,strict=True))


def geom(a,b):
    return mul(a,transpose(b))


def apply(eta,U,V,G,eta_right=None):
    return minus(U,scale(eta,mul(G,V))),minus(V,scale(eta if eta_right is None else eta_right,mul(transpose(G),U)))


def held(W,key_bottom=-2):
    return 1+W[0][0]+W[1][0]+key_bottom*(W[0][1]+1+W[1][1])


def main():
    rng=Random(434073)

    def rand(m,n):
        return tuple(tuple(F(rng.randint(-7,7),rng.randint(1,5)) for _ in range(n)) for _ in range(m))

    cases=0
    for m,n,r,trial in product(range(1,5),range(1,5),range(1,4),range(2)):
        U,V,G,A,B=rand(m,r),rand(n,r),rand(m,n),rand(m,r),rand(n,r)
        eta=F(rng.randint(-4,4),rng.randint(1,7))
        Q,K=apply(eta,U,V,G)
        change=minus(geom(Q,K),geom(U,V))
        first=add(mul(G,geom(V,V)),mul(geom(U,U),G))
        second=mul(mul(G,geom(V,U)),G)
        assert change==add(scale(-eta,first),scale(eta**2,second))
        gram=lambda x: mul(transpose(x),x)
        left_grad,right_grad=mul(G,V),mul(transpose(G),U)
        assert minus(minus(gram(Q),gram(K)),minus(gram(U),gram(V)))==scale(eta**2,minus(gram(left_grad),gram(right_grad)))
        zU,zV=scale(0,U),scale(0,V)
        assert apply(eta,zU,zV,G)==(zU,zV)
        assert geom(*apply(eta,U,zV,G))==scale(-eta,mul(geom(U,U),G))
        assert geom(*apply(eta,zU,V,G))==scale(-eta,mul(G,geom(V,V)))
        # Symmetric difference cancels the quadratic term for a linear dense loss.
        t=F(trial+1,7)
        hi=dot(G,geom(add(U,scale(t,A)),add(V,scale(t,B))))
        lo=dot(G,geom(minus(U,scale(t,A)),minus(V,scale(t,B))))
        assert (hi-lo)/(2*t)==dot(left_grad,A)+dot(right_grad,B)
        O=tuple(tuple((-1)**i if j==r-1-i else 0 for j in range(r)) for i in range(r))
        assert geom(mul(U,O),mul(V,O))==geom(U,V)
        assert apply(eta,mul(U,O),mul(V,O),G)==(mul(Q,O),mul(K,O))
        a=F([-3,2,5][(r+n+m)%3],trial+1)
        assert geom(scale(a,U),scale(1/a,V))==geom(U,V)
        assert apply(eta*a*a,scale(a,U),scale(1/a,V),G,eta/(a*a))==(scale(a,Q),scale(1/a,K))
        u_scaled,v_scaled=scale(a,U),scale(1/a,V)
        both_native=geom(*apply(eta,u_scaled,v_scaled,G))
        scaled_first=add(mul(G,geom(v_scaled,v_scaled)),mul(geom(u_scaled,u_scaled),G))
        assert minus(geom(Q,K),both_native)==scale(-eta,minus(first,scaled_first))
        cases+=1
    U,V=((F(2),),(F(0),)),((F(1,2),),(F(0),))
    G=((0,1),(1,0))
    H=((0,1),(0,0))
    balanced=((1,),(0,))
    W=geom(U,V)
    assert held(W)==0 and geom(V,U)==W and dot(G,W)==0
    for i in range(120):
        eta=F(1,2**i)
        pos,neg=geom(*apply(eta,U,V,G)),geom(*apply(eta,V,U,G))
        assert dot(G,pos)==dot(G,neg)==-F(17,4)*eta<0
        assert held(pos)==F(31,4)*eta-2*eta**2>0
        assert held(neg)==-F(7,2)*eta-2*eta**2<0
        q,k=apply(eta,balanced,balanced,H)
        assert (mul(transpose(q),q)[0][0] - mul(transpose(k),k)[0][0])==-eta*eta
    pos,neg=geom(*apply(F(1,10),U,V,G)),geom(*apply(F(1,10),V,U,G))
    strict_held=(held(W,F(-19,10)),held(pos,F(-19,10)),held(neg,F(-19,10)))
    assert strict_held==(F(1,10),F(102,125),F(-543,2000))
    print(json.dumps({"rectangular_matrix_cases":cases,"gradient_pairing_symmetric_difference_cases":cases,
                      "reciprocal_rate_transport_cases":cases,"orthogonal_common_gauge_cases":cases,
                      "equal_effective_update_difference_cases":cases,
                      "paired_opposite_held_exact_training_descent_cases":120,"balanced_quadratic_drift_cases":120,
                      "two_factor_zero_and_one_zero_cases":3*cases,"strict_initial_margin_variant":[str(x) for x in strict_held],
                      "seed":434073},sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()
