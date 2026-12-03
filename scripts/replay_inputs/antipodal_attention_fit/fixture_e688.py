"""Independent rational and outward-interval tests of the frozen antipodal optimum."""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations
from math import isqrt
import json


@dataclass(frozen=True)
class Box:
    lo: F
    hi: F

    def __post_init__(self):
        assert self.lo <= self.hi

    def __add__(self, x):
        return Box(self.lo+x.lo,self.hi+x.hi)

    def __sub__(self, x):
        return Box(self.lo-x.hi,self.hi-x.lo)

    def __mul__(self, x):
        ends = tuple(a*b for a in (self.lo,self.hi) for b in (x.lo,x.hi))
        return project_out(Box(min(ends),max(ends)))

    def over(self, x):
        assert x.lo > 0
        return self*Box(1/x.hi,1/x.lo)

    def scale(self, factor):
        return self*fixed(factor)

    def digits(self, digits=13):
        factor = 10**digits
        lo = self.lo*factor//1
        hi = -(-self.hi*factor//1)

        def render(m):
            a,b = divmod(abs(m),factor)
            return ("-" if m < 0 else "") + f"{a}.{b:0{digits}d}"

        return [render(lo),render(hi)]


def fixed(x):
    return Box(F(x),F(x))


def total(values):
    acc = fixed(0)
    for x in values:
        acc += x
    return acc


def project_out(x):
    radix = 1 << 104
    return Box(F(x.lo*radix//1,radix),F(-(-x.hi*radix//1),radix))


def positive_exponential(x):
    assert 0 <= x <= 6
    accum = term = F(1)
    for n in range(1,58):
        term *= x/n
        accum += term
    tail = term*x/58/(1-x/59)
    return project_out(Box(accum,accum+tail))


def softmax(logits):
    floor = min(logits)
    w = tuple(positive_exponential(z-floor) for z in logits)
    den = total(w)
    return tuple(a.over(den) for a in w)


def log_unit(x):
    assert 1 <= x <= 2
    t = (x-1)/(x+1)
    n = 38
    acc = 2*sum(t**(2*j+1)/(2*j+1) for j in range(n))
    tail = 2*t**(2*n+1)/((2*n+1)*(1-t*t))
    return project_out(Box(acc,acc+tail))


def logarithm(x):
    assert x > 0
    k = 0
    while x < 1:
        x *= 2
        k -= 1
    while x > 2:
        x /= 2
        k += 1
    return log_unit(x)+log_unit(F(2)).scale(k)


def log_box(x):
    return Box(logarithm(x.lo).lo,logarithm(x.hi).hi)


def centered_norm(a,b):
    return (1+a*a-b*b)/2


def fit_two(a,b):
    x = centered_norm(a,b)
    return ((x+a)/2,(x-a)/2,(1-x+b)/2,(1-x-b)/2)


def fit_by_logits(z,p):
    a = fixed(0) if z[0]==z[1] else p[0]-p[1]
    b = fixed(0) if z[2]==z[3] else p[2]-p[3]
    x = (fixed(1)+a*a-b*b).scale(F(1,2))
    result = ((x+a).scale(F(1,2)),(x-a).scale(F(1,2)),
              (fixed(1)-x+b).scale(F(1,2)),(fixed(1)-x-b).scale(F(1,2)))
    assert all(r.lo>0 for r in result)
    return result


def kl(p,q):
    return total(a*(log_box(a)-log_box(b)) for a,b in zip(p,q,strict=True))


def rational_four_censuses():
    census, changed = 0,0
    for mass in range(4,13):
        for cuts in combinations(range(1,mass),3):
            ends = (0,*cuts,mass)
            p = tuple(F(ends[i+1]-ends[i],mass) for i in range(4))
            a,b = p[0]-p[1],p[2]-p[3]
            assert abs(a)+abs(b)<1
            q = fit_two(a,b)
            assert min(q)>0 and sum(q)==1 and (q[0]-q[1],q[2]-q[3])==(a,b)
            assert q[0]*q[1]==q[2]*q[3]
            assert 2*(p[0]*p[1]-p[2]*p[3]) == p[0]+p[1]-q[0]-q[1]
            assert (q==p)==(p[0]*p[1]==p[2]*p[3])
            changed += q!=p
            census += 1
    return {"rational_four_cell_rows":census,"strict_pair_product_obstructions":changed}


def exact_sqrt(x):
    assert isinstance(x,F) and x>=0
    num,den = isqrt(x.numerator),isqrt(x.denominator)
    assert num*num==x.numerator and den*den==x.denominator
    return F(num,den)


def sqrt_box(x):
    assert x >= 0
    scale = 1<<104
    z = isqrt((x.numerator*scale**2)//x.denominator)
    return Box(F(z,scale),F(z+1,scale))


def close_curve(moments,c):
    return total(sqrt_box(d*d+4*c) for d in moments)


def solve_closure(moments):
    lo,hi = F(0),F(1)
    assert close_curve(moments,lo).hi < 1 < close_curve(moments,hi).lo
    for _ in range(60):
        middle = (lo+hi)/2
        enclosure = close_curve(moments,middle)
        if enclosure.hi < 1:
            lo = middle
        elif enclosure.lo > 1:
            hi = middle
        else:
            raise AssertionError("closure midpoint sign unresolved")
    assert lo>0
    return lo,hi


def many_axes():
    count = 0
    for dim in (3,4,5):
        for j in range(12):
            raw = tuple(1+((11*i+17*j+3*i*j+i*i)%23) for i in range(dim*2))
            p = tuple(F(x,sum(raw)) for x in raw)
            moments = tuple(p[2*i]-p[2*i+1] for i in range(dim))
            lo,hi = solve_closure(moments)
            q = tuple(
                q for m in moments
                for q in (Box(sqrt_box(m*m+4*lo).lo,sqrt_box(m*m+4*hi).hi)+fixed(m),
                           Box(sqrt_box(m*m+4*lo).lo,sqrt_box(m*m+4*hi).hi)-fixed(m))
            )
            q=tuple(item.scale(F(1,2)) for item in q)
            con = total(q)
            assert con.lo <= 1 <= con.hi and min(y.lo for y in q)>0
            assert max(y.hi-y.lo for y in q)<F(1,10**15)
            count += 1
    half = (F(2),F(5,3),F(3,2))
    raw = tuple(x for t in half for x in (t,1/t))
    reference = tuple(y/sum(raw) for y in raw)
    common = 1/sum(raw)**2
    altered,eps = list(reference),F(1,138)
    for i in (0,1):
        altered[i] += eps
        altered[2+i] -= eps
    assert min(altered)>0 and sum(altered)==1
    moments = tuple(altered[2*i]-altered[2*i+1] for i in range(len(half)))
    closed = tuple(
        v for d in moments for v in ((exact_sqrt(d*d+4*common)+d)/2,(exact_sqrt(d*d+4*common)-d)/2)
    )
    assert closed==reference and altered!=list(reference)
    return {"exact_three_axis_pair_product":str(common),"exact_three_axis_recovery":True,
            "strict_positive_closure_brackets":count}


def exact_witness():
    keys = ((1,0),(-1,0),(0,1),(0,-1))
    trials = []
    for q in keys[:3]:
        d = tuple(F(q[0]*k[0]+2*q[1]*k[1]) for k in keys)
        r = tuple(x-F(k[0]**2+2*k[1]**2,2) for x,k in zip(d,keys,strict=True))
        assert r[0]+r[1]-r[2]-r[3]==1
        p,base = softmax(r),softmax(d)
        fit = fit_by_logits(r,p)
        refit_error,original_error,recoverable = kl(p,fit),kl(p,base),kl(fit,base)
        needle=original_error-refit_error-recoverable
        assert needle.lo<=0<=needle.hi and min(refit_error.lo,recoverable.lo)>0
        for i,j in combinations(range(4),2):
            if r[i] == r[j]:
                assert fit[i] == fit[j] and d[i] == d[j]
            elif r[i] > r[j]:
                assert fit[i].lo>fit[j].hi and d[i]>d[j]
            else:
                assert fit[i].hi<fit[j].lo and d[i]<d[j]
        for enclosure in (refit_error,original_error,recoverable):
            assert enclosure.hi-enclosure.lo<F(1,10**18)
        trials.append((refit_error,original_error,recoverable))
    return {
        "minimum_KL_nats_each_query":[x[0].digits() for x in trials],
        "linear_part_KL_nats_each_query":[x[1].digits() for x in trials],
        "query_refit_KL_reduction_nats_each_query":[x[2].digits() for x in trials],
        "minimum_summed_KL_nats":total(x[0] for x in trials).digits(),
        "linear_part_summed_KL_nats":total(x[1] for x in trials).digits(),
        "query_refit_summed_KL_reduction_nats":total(x[2] for x in trials).digits(),
        "all_three_full_orders_and_ties_preserved":True,
        "radial_log_pair_product_ratio":"1",
        "maximum_KL_enclosure_width_below_1e_18":True,
    }


if __name__=="__main__":
    print(json.dumps({"study":"e688-antipodal-fixed-key-attention-fit","generated_only":True,
                      "rational_two_axis":rational_four_censuses(),
                      "general_axes":many_axes(),
                      "e687_anisotropic_exact_score_witness":exact_witness()},sort_keys=True,indent=2))
