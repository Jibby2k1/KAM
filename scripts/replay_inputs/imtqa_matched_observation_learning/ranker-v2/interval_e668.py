"""Independent outward binary64 and Decimal enclosures for the E668 chart."""

from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN
from fractions import Fraction
from math import frexp, ldexp
import numpy as np

QUANT=50
LIMB_BITS=17
LIMB=1<<LIMB_BITS
BLOCK=1024
D=Decimal.from_float
UP=Context(prec=56,rounding=ROUND_CEILING)
DOWN=Context(prec=56,rounding=ROUND_FLOOR)
NEAR=Context(prec=56,rounding=ROUND_HALF_EVEN)
ONE=Decimal(1)
ZERO=Decimal(0)


def require(ok,label):
    if not ok:
        raise ValueError('e668-'+label)


def lo(x):
    return np.nextafter(x,-np.inf)


def hi(x):
    return np.nextafter(x,np.inf)


def point(x):
    return x,x


def add(x,y):
    return lo(x[0]+y[0]),hi(x[1]+y[1])


def sub(x,y):
    return lo(x[0]-y[1]),hi(x[1]-y[0])


def mul(x,y):
    values=[a*b for a in x for b in y]
    return lo(np.minimum.reduce(values)),hi(np.maximum.reduce(values))


def divide(x,positive):
    require(np.all(positive>0),'positive-exact-interval-divisor')
    return lo(x[0]/positive),hi(x[1]/positive)


def square(x):
    a,b=x
    maximum=np.maximum(np.abs(a),np.abs(b))
    minimum=np.where((a<=0)&(b>=0),0.,np.minimum(np.abs(a),np.abs(b)))
    return np.maximum(0.,lo(minimum*minimum)),hi(maximum*maximum)


def norm2_interval(x,axis):
    sq=sum_bounds(square(x),axis)
    return np.maximum(0,lo(np.sqrt(np.maximum(sq[0],0)))),hi(np.sqrt(np.maximum(sq[1],0)))


def sum_out(x,axis,round_up):
    direction=hi if round_up else lo
    lane=np.moveaxis(x,axis,0)
    total=np.zeros(lane.shape[1:],dtype=np.float64)
    for value in lane:
        total=direction(total+value)
    return total


def sum_bounds(x,axis):
    return sum_out(x[0],axis,False),sum_out(x[1],axis,True)


def radius_around(x,a):
    return hi(np.maximum(np.abs(x[0]-a),np.abs(x[1]-a)))


def magnitude(x):
    return np.maximum(np.abs(x[0]),np.abs(x[1]))


def center(x,axis=0):
    n=x[0].shape[axis]
    mid=divide(sum_bounds(x,axis),n)
    return sub(x,tuple(np.expand_dims(value,axis) for value in mid))


def squeeze(x,axis):
    return tuple(np.squeeze(a,axis=axis) for a in x)


def _limbs(x):
    maximum=float(np.max(np.abs(x),initial=0.0))
    require(np.isfinite(maximum) and maximum<=2.**60,'exact-quantizer-finite-range')
    e=max(-240,frexp(maximum)[1]-QUANT)
    a=np.rint(np.ldexp(x,-e)).astype(np.int64)
    require(np.max(np.abs(a),initial=0)<=(1<<QUANT),'exact-quantizer-limb-range')
    high_low,c=np.divmod(a,LIMB)
    a_hi,b=np.divmod(high_low,LIMB)
    return tuple(z.astype(np.float64) for z in (c,b,a_hi)),e,a


def exact_dot(a,b):
    """Bound the real matrix product of exact stored binary64 values.

    Integer-valued float64 limbs use double BLAS only after bounding every
    product and any partial sum well below 2**53, independent of reduction order.
    """
    require(a.ndim==b.ndim==2 and a.dtype==b.dtype==np.float64 and
            0<a.shape[1]==b.shape[0]<=BLOCK,'bounded-finite-binary-dot')
    u,ax,aq=_limbs(a)
    v,bx,bq=_limbs(b)
    n=a.shape[1]
    require(n*LIMB**2<2**53,'exact-float-integer-limb-reduction')
    bounds=point(np.zeros((len(a),b.shape[1]),dtype=np.float64))
    for i,x in enumerate(u):
        for j,y in enumerate(v):
            part=x@y
            require(np.isfinite(part).all() and np.max(np.abs(part),initial=0)<=n*LIMB**2 and
                    np.equal(part,np.rint(part)).all(),'bounded-integer-matmul-implementation')
            bounds=add(bounds,point(np.ldexp(part,ax+bx+(i+j)*LIMB_BITS)))
    a_norm=hi(np.ldexp(np.abs(aq).sum(axis=1,dtype=np.int64).astype(np.float64),ax))
    b_norm=hi(np.ldexp(np.abs(bq).sum(axis=0,dtype=np.int64).astype(np.float64),bx))
    pa,pb=ldexp(1.0,ax-1),ldexp(1.0,bx-1)
    err=hi(hi(hi(pa*b_norm)[None,:]+hi(pb*a_norm)[:,None])+hi(n*hi(pa*pb)))
    return lo(bounds[0]-err),hi(bounds[1]+err)


def dot_bounds(left,right):
    require(0<left[0].shape[1]<=BLOCK,'verified-interval-product-inner-dimension')
    a=(left[0]+left[1])*.5
    b=(right[0]+right[1])*.5
    ar,br=radius_around(left,a),radius_around(right,b)
    aa=hi(norm2_interval(point(a),1)[1])
    bb=hi(norm2_interval(point(b),0)[1])
    au=hi(norm2_interval(point(ar),1)[1])
    bu=hi(norm2_interval(point(br),0)[1])
    error=hi(hi(hi(au[:,None]*bb[None,:])+hi(aa[:,None]*bu[None,:]))+hi(au[:,None]*bu[None,:]))
    v=exact_dot(a,b)
    return lo(v[0]-error),hi(v[1]+error)


def covariance(x):
    d=x[0].shape[1]
    g=point(np.zeros((d,d),dtype=np.float64))
    for start in range(0,len(x[0]),BLOCK):
        block=tuple(a[start:start+BLOCK] for a in x)
        g=add(g,dot_bounds(tuple(z.T for z in block),block))
    return combine_symmetric(g)


def combine_symmetric(w):
    result=np.maximum(w[0],w[0].T),np.minimum(w[1],w[1].T)
    require(np.all(result[0]<=result[1]),'complete-consistent-symmetric-interval')
    return result


def max_abs_rows(w):
    return float(np.max(sum_out(magnitude(w),1,True),initial=0.))


def rmse_bounds(ragged,indptr,centered):
    n=len(indptr)-1
    variances=[]
    for i,j in zip(indptr[:-1],indptr[1:],strict=True):
        bank=tuple(x[i:j] for x in ragged)
        if centered:
            bank=center(bank)
        variances.append(divide(sum_bounds(square(bank),0),j-i))
    interval=divide(sum_bounds(tuple(np.array(x) for x in zip(*variances,strict=True)),0),n)
    return max(0.,float(lo(np.sqrt(max(0,interval[0]))))),float(hi(np.sqrt(interval[1])))


def _dlo(x):
    f=float(x)
    return float(lo(f)) if D(f)>x else f


def _dhi(x):
    f=float(x)
    return float(hi(f)) if D(f)<x else f


def _exp_bound(t,upper):
    center=NEAR.exp(t)
    return NEAR.next_plus(center) if upper else NEAR.next_minus(center)


def _prob(m,upper):
    # p(m)=1/(1+exp(m)). Exp is monotonically increasing and
    # Decimal exp is correctly rounded half even at the chosen precision.
    if upper:
        return UP.divide(ONE,DOWN.add(ONE,_exp_bound(m,False)))
    return DOWN.divide(ONE,UP.add(ONE,_exp_bound(m,True)))


def probability(m):
    return (np.array([_dlo(_prob(D(float(v)),False)) for v in m[1]],dtype=np.float64),
            np.array([_dhi(_prob(D(float(v)),True)) for v in m[0]],dtype=np.float64))


def softplus(m,upper):
    ctx=UP if upper else DOWN
    y=ctx.add(ONE,_exp_bound(m,upper))
    center=NEAR.ln(y)
    return NEAR.next_plus(center) if upper else NEAR.next_minus(center)


def loss_bounds(m):
    low=sum((Fraction(softplus(D(float(x)).copy_negate(),False)) for x in m[1]),Fraction())
    high=sum((Fraction(softplus(D(float(x)).copy_negate(),True)) for x in m[0]),Fraction())
    return _dlo(low/len(m[0])),_dhi(high/len(m[0]))


def sqrt_inverse_bounds(n):
    result=np.sqrt(float(n))
    x=np.float64(1.0/result)
    low,high=float(lo(x)),float(hi(x))
    # Verify with exact rational products. Do not rely on unverified two-round sqrt/div.
    while Fraction(low)**2*n>1:
        low=float(lo(low))
    while Fraction(high)**2*n<1:
        high=float(hi(high))
    return low,high
