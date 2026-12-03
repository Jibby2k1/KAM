"""Outward rational controls for the fixed-antipodal-key functional write region."""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
import json


@dataclass(frozen=True)
class Bounds:
    lo: F
    hi: F

    @classmethod
    def exact(cls, n):
        return cls(F(n), F(n))

    def __add__(self, other):
        return Bounds(self.lo + other.lo, self.hi + other.hi)

    def __sub__(self, other):
        return Bounds(self.lo - other.hi, self.hi - other.lo)

    def __mul__(self, other):
        corners = [a*b for a,b in product((self.lo,self.hi),(other.lo,other.hi))]
        return Bounds(min(corners),max(corners))

    def __truediv__(self, other):
        assert other.lo > 0
        return self * Bounds(1/other.hi,1/other.lo)

    def squared(self):
        corners = [self.lo**2,self.hi**2]
        floor = 0 if self.lo <= 0 <= self.hi else min(corners)
        return Bounds(floor,max(corners))


ONE = Bounds.exact(1)
TWO = Bounds.exact(2)


def exp_enclosure(value):
    if value < 0:
        return ONE / exp_enclosure(-value)
    term,total=F(1),F(1)
    for rank in range(1,64):
        term *= value/rank
        total += term
    first_omitted = term * value / 64
    return Bounds(total,total + first_omitted/(1-value/65))


def monotone_root(function, lo=F(0), hi=F(1)):
    assert function(lo)<=0<=function(hi)
    for _ in range(172):
        mid=(lo+hi)/2
        if function(mid)<0:
            lo=mid
        else:
            hi=mid
    return Bounds(lo,hi)


def format_outward(bounds, places=12):
    denom=10**places
    low=(bounds.lo.numerator*denom)//bounds.lo.denominator
    high=-((-bounds.hi.numerator*denom)//bounds.hi.denominator)
    def decimal(word):
        sign="-" if word<0 else ""
        mantissa=abs(word)
        return f"{sign}{mantissa//denom}.{mantissa%denom:0{places}d}"
    return [decimal(low),decimal(high)]


def determinant(matrix):
    a,b,c=matrix
    return a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0])


def score_controls():
    rows=((-1,-1,F(1,2),F(-3,2)),(-1,-1,F(-3,2),F(1,2)),(1,-3,F(-1,2),F(-1,2)))
    dot=((0,0,1,-1),(0,0,-1,1),(2,-2,0,0))
    for i,a,b in product(range(3),range(4),range(4)):
        assert (rows[i][a]<rows[i][b])==(dot[i][a]<dot[i][b])
        assert (rows[i][a]==rows[i][b])==(dot[i][a]==dot[i][b])
    rank_witness=tuple(tuple(x-row[0] for x in row[1:]) for row in rows)
    assert abs(determinant(rank_witness))==8
    return rows[0],str(determinant(rank_witness))


def feasible(s,b):
    return s>0 and abs(b)<1-s and 2*s-1+b*b>=0


def write(p):
    return p[0]+p[1],p[2]-p[3]


def normalized(weights):
    return tuple(q/sum(weights) for q in weights)


def exact_region_controls():
    fit_ratios=[F(n,d) for n,d in product(range(1,10),repeat=2)]
    for u,v in product(fit_ratios,repeat=2):
        candidate=normalized((u,1/u,v,1/v))
        s,b=write(candidate)
        assert feasible(s,b)
        assert 2*s-1+b*b==(candidate[0]-candidate[1])**2
    target_unattainable=0
    for integers in product(range(1,7),repeat=4):
        target=normalized(tuple(map(F,integers)))
        s,b=write(target)
        slack=2*s-1+b*b
        products=target[0]*target[1]-target[2]*target[3]
        assert slack==(target[0]-target[1])**2+4*products
        if feasible(s,b):
            assert slack<s*s
        else:
            target_unattainable+=1
            assert slack<0
            assert feasible(s-slack/2,b)
    left=(F(4,25),F(4,25),F(16,25),F(1,25))
    right=(F(4,25),F(4,25),F(1,25),F(16,25))
    for p in (left,right):
        assert sum(p)==1 and p[0]*p[1]==p[2]*p[3] and feasible(*write(p))
    midpoint=tuple((a+b)/2 for a,b in zip(left,right,strict=True))
    assert not feasible(*write(midpoint))
    return {"exact_fixed_dot_rows":len(fit_ratios)**2,"exact_positive_source_examples":6**4,
            "source_targets_outside_region":target_unattainable,
            "nonconvexity_feasible_s":"8/25","nonconvexity_feasible_b":["-3/5","3/5"],
            "nonconvexity_midpoint_unreachable":True}


def witness():
    row,det=score_controls()
    weights=[exp_enclosure(F(score)) for score in row]
    denom=sum(weights,Bounds.exact(0))
    p=[w/denom for w in weights]
    s=p[0]+p[1]
    b=p[2]-p[3]
    slack=TWO*s-ONE+b.squared()
    assert slack.hi<0
    l1=(ONE-b.squared())/TWO-s
    assert l1.lo>0
    low=monotone_root(lambda z:z**3/2+(F(1,2)+s.hi)*z-b.lo)
    high=monotone_root(lambda z:z**3/2+(F(1,2)+s.lo)*z-b.hi)
    b_star=Bounds(low.lo,high.hi)
    s_star=(ONE-b_star.squared())/TWO
    assert b_star.lo>b.hi and s_star.lo>s.hi and b_star.hi+s_star.hi<1
    distance_squared=(s_star-s).squared()+(b_star-b).squared()
    assert 0<distance_squared.lo<distance_squared.hi<1
    distance=Bounds(
        monotone_root(lambda z:z*z-distance_squared.lo).lo,
        monotone_root(lambda z:z*z-distance_squared.hi).hi,
    )
    # Independent rational grid bound for the distance-to-region calculation.
    for step in range(1000):
        grid_b=F(step,1000)
        grid_s=(1-grid_b**2)/2
        candidate=(Bounds.exact(grid_s)-s).squared()+(Bounds.exact(grid_b)-b).squared()
        assert distance_squared.hi < candidate.lo
    return {
        "anchored_radial_determinant":det,"all_48_dot_orders_and_ties_match":True,
        "radial_s":format_outward(s),"radial_b":format_outward(b),
        "negative_feasibility_slack":format_outward(slack),
        "sharp_l1_value_distance":format_outward(l1),
        "sharp_l2_value_distance":format_outward(distance),
        "closest_l2_s":format_outward(s_star),"closest_l2_b":format_outward(b_star),
        "independent_competing_boundary_grid":1000,
    }


if __name__ == "__main__":
    print(json.dumps({"generated_only":True, "region":exact_region_controls(), "radial":witness()},
                     sort_keys=True,separators=(",",":")))
