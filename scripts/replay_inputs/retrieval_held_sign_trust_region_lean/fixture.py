"""Check the held interval and both null worlds in exact rational arithmetic."""
from fractions import Fraction as F
from itertools import product
import json
from random import Random


def dot(x,y):
    return sum(a*b for a,b in zip(x,y,strict=True))


def matvec(A,x):
    return tuple(dot(row,x) for row in A)


def plus(x,y):
    return tuple(a+b for a,b in zip(x,y,strict=True))


def scale(a,x):
    return tuple(a*b for b in x)


def sqnorm(x):
    return dot(x,x)


def main():
    rng=Random(433013)

    def rand():
        return F(rng.randint(-7,7),rng.randint(1,5))

    lifts=interval_samples=exact_worlds=rep_checks=independent_feasible=zero_sign_controls=0
    residual_budget_checks=0
    for n,m,seed_index in product(range(2,6),range(1,5),range(8)):
        # Equal first and last columns enforce a genuine hidden axis; a zero last
        # output coordinate exposes the distinction between an arbitrary dual and range dual.
        A=[]
        for i in range(m):
            first=F(1) if i==0 else rand()
            A.append((first,*(rand() for _ in range(n-2)),first))
        A.append((F(0),)*n)
        AT=tuple(zip(*A,strict=True))
        p=tuple(rand() for _ in range(n))
        lift=(F(1),*(F(0) for _ in range(n-1)))
        null=(F(-1),*(F(0) for _ in range(n-2)),F(1))
        base=matvec(A,p)
        u=matvec(A,lift)
        z=matvec(AT,u)
        assert sqnorm(u)>0 and matvec(A,null)==(0,)*(m+1) and dot(z,null)==0
        a=F(1+seed_index,5+seed_index)
        radius_sq=a*a*sqnorm(u)
        width=a*sqnorm(u)
        lower,upper=plus(p,scale(-a,lift)),plus(p,scale(a,lift))
        observed=plus(base,(F(0),)*m+(F(3,7),))
        c=dot(z,p)
        for w,expected in ((lower,c-width),(upper,c+width)):
            assert sqnorm(plus(matvec(A,w),scale(-1,base)))==radius_sq
            assert dot(z,w)==expected
            lifts+=1
        for num in range(9):
            frac=F(num,8)
            w=plus(scale(frac,upper),scale(1-frac,lower))
            assert dot(z,w)==c+(2*frac-1)*width
            yw=matvec(A,w)
            fit_change_sq=sqnorm(plus(yw,scale(-1,base)))
            assert fit_change_sq<=radius_sq
            assert sqnorm(plus(yw,scale(-1,observed)))==fit_change_sq+F(9,49)
            residual_budget_checks+=1
            interval_samples+=1
        for j in range(12):
            delta=tuple(rand() for _ in range(n))
            dy=matvec(A,delta)
            if sqnorm(dy)<=radius_sq:
                assert (dot(z,delta))**2<=width**2
                independent_feasible+=1
        off=plus(u,(F(0),)*m + (F(2,3),))
        assert matvec(AT,off)==z and sqnorm(off)==sqnorm(u)+F(4,9)
        rep_checks+=1
        z_unobservable=plus(z, (F(0),)*(n-1)+(F(1),))
        # Solve only along the known hidden axis, checking all original fit observations.
        for target in (F(-11,7),F(-1),F(0),F(1),F(15,2)):
            w=plus(p,scale(target-dot(z_unobservable,p),null))
            assert matvec(A,w)==base and dot(z_unobservable,w)==target
            exact_worlds+=1
        for b in (a,F(0),-a):
            boundary=scale(b,lift)
            yl=dot(z,plus(boundary,scale(-a,lift)))
            yr=dot(z,plus(boundary,scale(a,lift)))
            assert yl<=0<=yr and (yl==0 or yr==0)==(b!=0)
            zero_sign_controls+=1
    L=((F(1),F(0)),(F(0), F(1,128)))
    p=(F(0),F(1))
    null_when_zero=(F(0),F(1))
    collapsed=((F(1),F(0)),(F(0), F(0)))
    assert matvec(collapsed,null_when_zero)==(0,0)
    # Small nonzero axis has finite but large leverage. Its threshold budget permits a tie.
    u=(F(0),F(128))
    assert matvec(tuple(zip(*L,strict=True)),u)==(0,1)
    rho=F(1,128)
    margin_width=rho*128
    assert margin_width==1 and sqnorm(matvec(L,scale(-1,p)))==rho*rho
    print(json.dumps({"seed":433013,"models":lifts//2,"exact_endpoint_lifts":lifts,
                      "exact_intermediate_lifts":interval_samples,"independent_feasible_points_checked":independent_feasible,
                      "off_range_residual_budget_checks":residual_budget_checks,
                      "larger_nonrange_representer_norm_cases":rep_checks,"identical_fit_null_worlds":exact_worlds,
                      "zero_crossing_or_contact_cases":zero_sign_controls,"small_positive_axis_leverage":16384,
                      "small_axis_certified_tie_at_budget":"1/128"},sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()
