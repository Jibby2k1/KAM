"""Independent Fraction controls and outward probability bounds for E693."""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations, product
import json


@dataclass(frozen=True)
class Interval:
    low: F
    high: F

    def __post_init__(self):
        assert self.low<=self.high

    def __add__(self, rhs):
        return Interval(self.low+rhs.low,self.high+rhs.high)

    def __sub__(self, rhs):
        return Interval(self.low-rhs.high,self.high-rhs.low)

    def __mul__(self, rhs):
        endpoints=tuple(a*b for a in (self.low,self.high) for b in (rhs.low,rhs.high))
        return outward(Interval(min(endpoints),max(endpoints)))

    def __truediv__(self, rhs):
        assert rhs.low>0
        return self*Interval(1/rhs.high,1/rhs.low)

    def bounds(self, digits=12):
        scale=10**digits
        return [render_scaled(self.low*scale//1,digits),
                render_scaled(-(-self.high*scale//1),digits)]

    def midpoint_text(self, digits=12):
        return render_scaled(int(round((self.low+self.high)*10**digits/2)),digits)


def render_scaled(value,digits):
    whole,fraction=divmod(abs(value),10**digits)
    return ("-" if value<0 else "")+f"{whole}.{fraction:0{digits}d}"


def point(x):
    return Interval(F(x),F(x))


def outward(result):
    scale=1<<116
    return Interval(F(result.low*scale//1,scale),F(-(-result.high*scale//1),scale))


def intersects(a,b):
    return max(a.low,b.low)<=min(a.high,b.high)


def enclosure_sum(xs):
    total=point(0)
    for x in xs:
        total+=x
    return total


def exponential_positive(x):
    """Halve to [0,1/2]; enclose the positive Taylor tail; square outward."""
    assert F(0)<=x<=4
    count=0
    while x>F(1,2):
        count+=1
        x/=2
    term=total=F(1)
    last=27
    for k in range(1,last+1):
        term*=x/k
        total+=term
    tail=(term*x/(last+1))/(1-x/(last+2))
    interval=outward(Interval(total,total+tail))
    for _ in range(count):
        interval=interval*interval
    return interval


def softmax(row):
    base=min(row)
    weights=[exponential_positive(z-base) for z in row]
    den=enclosure_sum(weights)
    return [weight/den for weight in weights]


def read(row,values):
    return sum(p*v for p,v in zip(row,values,strict=True))


def read_interval(row,values):
    return enclosure_sum(p*point(v) for p,v in zip(row,values,strict=True))


def refit_components(p):
    a,b=p[0]-p[1],p[2]-p[3]
    s=(1+a*a-b*b)/2
    return ((s+a)/2,(s-a)/2,(1-s+b)/2,(1-s-b)/2)


def profile_intervals(logits):
    p=softmax(logits)
    a=point(0) if logits[0]==logits[1] else p[0]-p[1]
    b=point(0) if logits[2]==logits[3] else p[2]-p[3]
    one,two=point(1),point(2)
    s=(one+a*a-b*b)/two
    r=((s+a)/two,(s-a)/two,(one-s+b)/two,(one-s-b)/two)
    delta=p[0]+p[1]-r[0]-r[1]
    from_product=two*(p[0]*p[1]-p[2]*p[3])
    assert intersects(delta,from_product) and delta.low>0
    probabilities={
        "radial": [x.midpoint_text() for x in p],
        "best_frozen_dot": [x.midpoint_text() for x in r],
    }
    payloads={
        "x_coordinate":(1,-1,0,0),
        "y_coordinate":(0,0,1,-1),
        "x_axis_indicator":(1,1,0,0),
        "y_axis_indicator":(0,0,1,1),
        "sign_reversed_x_indicator":(-1,-1,0,0),
    }
    witness={}
    for name,v in payloads.items():
        original,refitted=read_interval(p,v),read_interval(r,v)
        difference=original-refitted
        contrast=v[0]+v[1]-v[2]-v[3]
        predicted=delta*point(F(contrast,2))
        assert intersects(difference,predicted)
        if name in ("x_coordinate","y_coordinate"):
            assert difference.low<=0<=difference.high
        elif name=="x_axis_indicator":
            assert difference.low>0
        else:
            assert difference.high<0
        witness[name]={"radial":original.midpoint_text(),"best_frozen_dot":refitted.midpoint_text(),
                       "radial_minus_dot_bounds":difference.bounds()}
    assert all(x.high-x.low < F(1,10**21) for x in [*p,*r,delta])
    return {
        "key_order":["x+","x-","y+","y-"], "probability_midpoints":probabilities,
        "probability_enclosures":{"radial":[x.bounds() for x in p],"best_frozen_dot":[x.bounds() for x in r]},
        "x_pair_mass_radial":(p[0]+p[1]).midpoint_text(),
        "x_pair_mass_dot":(r[0]+r[1]).midpoint_text(),
        "y_pair_mass_radial":(p[2]+p[3]).midpoint_text(),
        "y_pair_mass_dot":(r[2]+r[3]).midpoint_text(),
        "delta_bounds":delta.bounds(),
        "four_residual_enclosures":[(p[i]-r[i]).bounds() for i in range(4)],
        "fixed_value_payload_readouts":witness,
    }


def anisotropic_witness():
    keys=((1,0),(-1,0),(0,1),(0,-1))
    names=("query_x_plus","query_x_minus","query_y_plus")
    output={}
    for name,q in zip(names,keys[:3],strict=True):
        logits=[F(q[0]*k[0]+2*q[1]*k[1])-F(k[0]**2+2*k[1]**2,2) for k in keys]
        assert logits[0]+logits[1]-logits[2]-logits[3]==1
        output[name]=profile_intervals(logits)
    return output


def rational_witnesses():
    numerators=(
        (5,5,3,3), (6,2,4,4), (4,4,4,4),
    )
    example={}
    for row,delta in zip(numerators,(F(1,8),F(-1,32),F(0)),strict=True):
        p=tuple(F(x,sum(row)) for x in row)
        r=refit_components(p)
        assert p[0]+p[1]-r[0]-r[1]==delta
        example[str(delta)]={"teacher":[str(x) for x in p],"best_dot":[str(x) for x in r]}
    rows,tests,zero=0,0,0
    vals=tuple(product((F(0),F(1,3),F(1)),repeat=4))
    for mass in range(4,13):
        for cuts in combinations(range(1,mass),3):
            slots=(0,*cuts,mass)
            p=tuple(F(slots[i+1]-slots[i],mass) for i in range(4))
            r=refit_components(p)
            delta=p[0]+p[1]-r[0]-r[1]
            assert delta==2*(p[0]*p[1]-p[2]*p[3])
            assert tuple(pi-ri for pi,ri in zip(p,r,strict=True))==(delta/2,delta/2,-delta/2,-delta/2)
            assert sum(abs(pi-ri) for pi,ri in zip(p,r,strict=True))/2==abs(delta)
            assert read(p,(1,-1,0,0))==read(r,(1,-1,0,0))
            assert read(p,(0,0,1,-1))==read(r,(0,0,1,-1))
            assert read(p,(5,-1,-3,7))==read(r,(5,-1,-3,7))
            assert read(p,(1,1,0,0))-read(r,(1,1,0,0))==delta
            assert read(p,(0,0,1,1))-read(r,(0,0,1,1))==-delta
            for v in vals:
                got=read(p,v)-read(r,v)
                c=v[0]+v[1]-v[2]-v[3]
                assert got==delta*c/2 and abs(got)<=abs(delta)
                assert (got==0)==(delta==0 or c==0)
                tests+=1
            zero+=delta==0
            rows+=1
    return {"rational_probability_rows":rows,"zero_residual_rows":zero,"distinct_value_payload_trials":tests,
            "fixed_manual_signed_and_zero_examples":example}


if __name__=="__main__":
    print(json.dumps({
        "study":"e693-antipodal-value-visibility","generated_only":True,
        "anisotropic_fixed_key_witness":anisotropic_witness(),
        "rational_controls":rational_witnesses(),
    },indent=2,sort_keys=True))
