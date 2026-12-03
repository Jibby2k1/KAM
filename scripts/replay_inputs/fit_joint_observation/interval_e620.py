"""Directed binary64 and correctly rounded Decimal certificates for E620."""

from decimal import Context, Decimal, ROUND_HALF_EVEN
from fractions import Fraction
from math import frexp, ldexp, sqrt

import numpy as np

import outward as o


CTX = Context(prec=50,rounding=ROUND_HALF_EVEN)
BITS = 52
WORD = 18
MASK = (1<<WORD)-1


def need(ok,why):
    if not ok:
        raise ValueError("e620-"+why)


def finite(a):
    lo,hi=a
    need(np.isfinite(lo).all() and np.isfinite(hi).all() and np.all(lo<=hi),"valid_finite_interval")
    return a


def point(x):
    a=np.asarray(x,dtype=np.float64)
    return a,a


def middle(x):
    return x[0]+(x[1]-x[0])*.5


def neg(x):
    return -x[1],-x[0]


def index(x,key):
    return x[0][key],x[1][key]


def transpose(x):
    return x[0].T,x[1].T


def join(values,axis=0):
    return tuple(np.concatenate([x[i] for x in values],axis=axis) for i in (0,1))


def expand(x,axis):
    return tuple(np.expand_dims(z,axis) for z in x)


def divide(a,b):
    need(np.all(b[0]>0.),"positive_interval_denominator")
    reciproc=(o.lower(1./b[1]),o.upper(1./b[0]))
    return finite(o.multiply(a,reciproc))


def scale(a,w):
    return o.multiply(a,point(w))


def reduce_all(a):
    return o.add_all(tuple(np.asarray(x).reshape(-1) for x in a),0)


def sqrt_limit(y,up):
    need(float(y)>=0.,"nonnegative_square_root_input")
    y=float(y)
    z=sqrt(y)
    if (Fraction(z)**2-Fraction(y))*(1 if up else -1)<0:
        z=float(o.upper(z) if up else o.lower(z))
    need((Fraction(z)**2-Fraction(y))*(1 if up else -1)>=0,"directed_square_root")
    return z


def sqrt_interval(a):
    return sqrt_limit(max(0.,float(a[0])),False),sqrt_limit(float(a[1]),True)


def quantize(x):
    peak=float(np.max(abs(x),initial=0.))
    need(np.isfinite(peak) and peak<=2.**60,"fixed_dot_input_scale")
    exp=max(-240,frexp(peak)[1]-BITS)
    words=np.rint(np.ldexp(x,-exp)).astype(np.int64)
    need(np.max(np.abs(words),initial=0)<=1<<BITS,"fixed_dot_integer_scale")
    return words,exp


def limbs(words):
    a=np.abs(words)
    return tuple(np.where(words<0,-part,part)
                 for i in range(3) for part in ((a>>(i*WORD))&MASK,))


def dot_exact(a,b):
    n=a.shape[1]
    need(a.dtype==b.dtype==np.float64 and a.ndim==b.ndim==2 and b.shape[0]==n
         and 0<n<=1536 and n*MASK**2<2**53 and n*(1<<BITS)<2**63,"bounded_exact_integer_limb_dot")
    if not np.any(a) or not np.any(b):
        return point(np.zeros((a.shape[0],b.shape[1])))
    aw,ae=quantize(a)
    bw,be=quantize(b)
    ap,bp=limbs(aw),limbs(bw)
    result=point(np.zeros((a.shape[0],b.shape[1])))
    for i,x in enumerate(ap):
        if not np.any(x):
            continue
        for j,y in enumerate(bp):
            if np.any(y):
                term=np.ldexp((x@y).astype(np.float64),ae+be+(i+j)*WORD)
                result=o.plus(result,point(term))
    # Integer absolute sums can exceed exact binary64 integer representation.
    # The upward step after cast and exact power-of-two scale encloses them.
    qa=o.upper(np.ldexp(np.abs(aw).sum(axis=1).astype(np.float64),ae))
    qb=o.upper(np.ldexp(np.abs(bw).sum(axis=0).astype(np.float64),be))
    erra,errb=ldexp(1.,ae-1),ldexp(1.,be-1)
    extra=o.upper(o.upper(o.upper(erra*qb)[None,:]+o.upper(errb*qa)[:,None])
                  +o.upper(n*o.upper(erra*errb)))
    return finite(o.widen(result,extra))


def matmul(a,b,*,tight=False):
    A,B=middle(a),middle(b)
    found=dot_exact(A,B)
    if a[0] is a[1] and b[0] is b[1]:
        return found
    rad_a=o.radius_at(a,A)
    rad_b=o.radius_at(b,B)
    if tight:
        e1=dot_exact(rad_a,abs(B))[1]
        e2=dot_exact(abs(A),rad_b)[1]
        e3=dot_exact(rad_a,rad_b)[1]
        return finite(o.widen(found,o.upper(o.upper(e1+e2)+e3)))
    da=rad_a.max(axis=1)
    db=rad_b.max(axis=0)
    sa=o.sum_out(abs(A),1,True)
    sb=o.sum_out(abs(B),0,True)
    first=o.upper(da[:,None]*sb[None,:])
    second=o.upper(sa[:,None]*db[None,:])
    last=o.upper(A.shape[1]*o.upper(da[:,None]*db[None,:]))
    return finite(o.widen(found,o.upper(o.upper(first+second)+last)))


def mean(a,axis):
    return o.positive_scale(o.add_all(a,axis),a[0].shape[axis])


def centered(a,axis):
    return o.minus(a,expand(mean(a,axis),axis))


def directed_float(d,up):
    value=float(d)
    need(np.isfinite(value),"finite_decimal_to_binary64")
    if (Decimal.from_float(value)<d if up else Decimal.from_float(value)>d):
        value=float(o.upper(value) if up else o.lower(value))
    need((Decimal.from_float(value)>=d if up else Decimal.from_float(value)<=d),
         "directed_decimal_conversion")
    return value


def transcend(x,op):
    out=[]
    for axis,endpoint in enumerate(x):
        a=np.asarray(endpoint,dtype=np.float64)
        convert=CTX.next_minus if axis==0 else CTX.next_plus
        result=[]
        for val in a.reshape(-1):
            original=Decimal.from_float(float(val))
            rounded=op(original)
            result.append(directed_float(convert(rounded),axis==1))
        out.append(np.asarray(result,dtype=np.float64).reshape(a.shape))
    return finite(tuple(out))


def logarithm(x):
    need(np.all(x[0]>0.),"positive_log_input")
    return transcend(x,CTX.ln)


def exponential(x):
    a,b=transcend(x,CTX.exp)
    return np.maximum(a,0.),b


def summand_softmax(x):
    pivot=float(np.max(middle(x)))
    e=exponential(o.minus(x,point(pivot)))
    mass=o.add_all(e,0)
    return o.plus(point(pivot),logarithm(mass)),divide(e,mass)


def sigmoid(x):
    # Evaluate each monotone endpoint without overflow.
    def endpoint(v,up):
        e=exponential(point(-abs(float(v))))
        denominator=o.plus(point(1.),e)
        result=divide(point(1.) if v>=0 else e,denominator)
        return float(result[1 if up else 0])
    return max(0.,endpoint(x[0],False)),min(1.,endpoint(x[1],True))


def softplus(x):
    def endpoint(v,up):
        e=exponential(point(-abs(float(v))))
        val=o.plus(point(max(0.,float(v))),logarithm(o.plus(point(1.),e)))
        return float(val[1 if up else 0])
    return max(0.,endpoint(x[0],False)),endpoint(x[1],True)
