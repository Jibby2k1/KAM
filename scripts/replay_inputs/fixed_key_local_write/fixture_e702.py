"""Independent exact tests for the finite write moments and local ball certificate."""

from fractions import Fraction as Q
from itertools import product
import json
import random


def dot(p, a):
    return sum(w*x for w,x in zip(p,a,strict=True))


def differences_squared(values):
    return max(sum((a-b)**2 for a,b in zip(v,w,strict=True)) for v,w in product(values,repeat=2))


def moment_replay():
    rng=random.Random(702019)
    count=256
    for _ in range(count):
        n=rng.randrange(3,12)
        raw=[rng.randrange(1,14) for _ in range(n)]
        p=[Q(w,sum(raw)) for w in raw]
        keys=[Q(rng.randrange(-12,13),rng.randrange(1,10)) for _ in range(n)]
        values=list(zip(*[[Q(rng.randrange(-19,20),rng.randrange(1,10)) for _ in range(n)]
                          for _ in range(3)],strict=True))
        R=Q(rng.randrange(-6,7),rng.randrange(1,12))
        x,y=(Q(rng.randrange(-12,13),rng.randrange(1,7)) for _ in range(2))
        a=[k*R*x for k in keys]
        b=[k*R*y for k in keys]
        ac=[k-dot(p,a) for k in a]
        bc=[k-dot(p,b) for k in b]
        dp=[w*k for w,k in zip(p,bc,strict=True)]
        ma=dot(dp,a)
        derivative=[]
        for v in zip(*values):
            # Differentiate the elementary p-dependent covariance expression.
            first=sum((d*k-w*ma)*value for d,k,w,value in zip(dp,ac,p,v,strict=True))
            expected=sum(w*aa*bb*(value-dot(p,v)) for w,aa,bb,value in zip(p,ac,bc,v,strict=True))
            assert first==expected
            derivative.append(first)
        DK=max(keys)-min(keys)
        upper_squared=differences_squared(values)*DK**4*R**4*x**2*y**2
        assert sum(a*a for a in derivative)<=upper_squared
        assert sum(dp)==0
    return count


def scalar_writes():
    k=(-2,-1,1,2)
    odd=(-1,2,-2,1)
    even=(1,-1,-1,1)
    for v in (odd,even):
        assert sum(v)==0 and sum(a*b for a,b in zip(k,v,strict=True))==0
    count=0
    for numerator,denominator in product(range(1,13),repeat=2):
        x=Q(numerator,denominator)
        raw=[x**d for d in k]
        p=[score/sum(raw) for score in raw]
        out_odd=dot(p,odd)
        out_even=dot(p,even)
        assert out_odd==(x-1)**3/(x**3+1)
        assert out_even==(x-1)**2*(x**2+x+1)/(1+x+x**3+x**4)
        assert (out_odd>0)==(x>1) and (out_odd<0)==(x<1)
        assert out_even>=0 and (out_even==0)==(x==1)
        count+=1
    return count


def contraction_replay():
    count=0
    for L in (Q(1,3),Q(1),Q(3,2),Q(11,4)):
        r=1/(2*L)
        u_bound=3/(8*L)
        f=lambda z: z+L*z*z/2
        ball=[r*Q(w,12) for w in range(-12,13)]
        for x,y in product(ball,repeat=2):
            u=u_bound if count%2 else -u_bound
            step=lambda z: u-(f(z)-z)
            assert abs(step(x))<=r
            assert abs(step(x)-step(y))<=abs(x-y)/2
            assert f(x)>=-u_bound
            count+=1
        assert f(-r)==-u_bound
        assert abs(-u_bound- (f(-r)+r))==r
    return count


if __name__=="__main__":
    print(json.dumps({"study":"kam-e702-fixed-key-local-write-v1",
                      "generated_finite_moment_banks":moment_replay(),
                      "positive_rational_exponent_cases":scalar_writes(),
                      "exact_quadratic_ball_pair_cases":contraction_replay(),
                      "quadratic_registered_ball_lower_boundary_is_attained":True},
                     sort_keys=True,indent=2,allow_nan=False))
