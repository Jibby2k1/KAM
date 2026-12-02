"""Independent rational square, ridge, covariance and partition-series checks."""
from fractions import Fraction as F
from itertools import product
import json


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def sub(a,b):
    return tuple(x-y for x,y in zip(a,b,strict=True))


def variance(p,b):
    mean=dot(p,b)
    return sum(r*(s-mean)**2 for r,s in zip(p,b,strict=True))


def quotient_series(a,b,size):
    out=[]
    for n in range(size):
        rest=sum(b[k]*out[n-k] for k in range(1,min(n+1,len(b))))
        out.append((a[n]-rest)/b[0])
    return out


def check():
    temperatures=(F(1,7),F(2,3),F(2),F(5))
    values=(F(-3),F(-1,2),F(0),F(1,3),F(5,2))
    square=0
    exact_witness=0
    for mu,g,d in product(temperatures,values,values):
        right=g*g/(2*mu)-(mu*d-g)**2/(2*mu)
        assert g*d-mu*d*d/2==right<=g*g/(2*mu)
        square+=1
    for mu,x,y in product(temperatures,values,values):
        f=lambda z:mu*z*z/2
        assert f(y)==f(x)+(mu*x)*(y-x)+mu*(y-x)**2/2
        assert f(x)-f(0)==(mu*x)**2/(2*mu)
        assert abs(x)==abs(mu*x)/mu
        exact_witness+=1
    quad=0
    for mu,ax,ay,cx,cy in product(temperatures,values,values,(F(0),F(1,3),F(3)),(F(0),F(1,2),F(2))):
        x=(ax,ay)
        minimum=(F(1,2),F(-2,7))
        isotropic=(mu+cx,mu+cy)
        u=(F(2,3),F(-1))
        z=sub(x,minimum)
        y=(ay,ax)
        detail=sub(y,x)
        value=lambda a:sum(k*r*r/2 for k,r in zip(isotropic,sub(a,minimum),strict=True))+dot(u,sub(a,minimum))**2/2
        gradient=tuple(k*r+s*dot(u,z) for k,r,s in zip(isotropic,z,u,strict=True))
        assert value(y)>=value(x)+dot(gradient,detail)+mu/2*dot(detail,detail)
        assert value(x)-value(minimum)<=dot(gradient,gradient)/(2*mu)
        assert mu**2*dot(z,z)<=dot(gradient,gradient)
        quad+=1
    weights=((F(1,3),F(1,3),F(1,3)),(F(0),F(3,7),F(4,7)),(F(1,5),F(1,10),F(7,10)))
    cov=0
    for p,x,y in product(weights,product(values,repeat=3),product(values,repeat=3)):
        xbar,ybar=dot(p,x),dot(p,y)
        cross=sum(k*(a-xbar)*(b-ybar) for k,a,b in zip(p,x,y,strict=True))
        assert cross==sum(k*a*b for k,a,b in zip(p,x,y,strict=True))-xbar*ybar
        vx,vy=variance(p,x),variance(p,y)
        assert vx>=0 and vy>=0 and vx*vy>=cross*cross
        cov+=1
    series=0
    for amplitude,b in product(((F(1),F(1),F(1)),(F(1,2),F(3),F(5)),(F(1,11),F(1),F(7,13))),product(values,repeat=3)):
        # Exact Taylor jets for exp(a_i + t b_i), where the positive amplitudes are exp(a_i).
        zeroth=sum(amplitude)
        partition=(zeroth,dot(amplitude,b),sum(k*x*x/2 for k,x in zip(amplitude,b,strict=True)))
        first,second=quotient_series((partition[1],2*partition[2]),partition,2)
        p=tuple(k/zeroth for k in amplitude)
        assert first==dot(p,b) and second==variance(p,b)
        # The affine summary shifts just the constant coefficient of the first derivative.
        support_slope=(b[0]+b[2])/2
        first_loss,second_loss=quotient_series((partition[1]-support_slope*partition[0],
                                                2*partition[2]-support_slope*partition[1]),partition,2)
        assert first_loss==first-support_slope and second_loss==second
        series+=1
    return {'generated_only':True,'completed_squares':square,'sharp_scalar_witnesses':exact_witness,
            'two_dimensional_ridge_checks':quad,'normalized_covariance_checks':cov,'partition_jet_checks':series,
            'all_exact_rational':True,'passed':True}


if __name__=='__main__':
    print(json.dumps(check(),sort_keys=True,separators=(',',':')))
