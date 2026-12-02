"""Exact dual-number and rational bracket fixtures for E356. Generated only."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
import json
from math import isqrt
from random import Random

FLOOR = F(1, 10**6)


@dataclass(frozen=True)
class Dual:
    value: F
    slope: F = F(0)

    def __add__(self, other):
        return Dual(self.value + other.value, self.slope + other.slope)

    def __sub__(self, other):
        return Dual(self.value - other.value, self.slope - other.slope)

    def __mul__(self, other):
        return Dual(self.value * other.value, self.value * other.slope + self.slope * other.value)

    def __truediv__(self, other):
        return Dual(self.value / other.value,
            (self.slope * other.value - self.value * other.slope) / (other.value*other.value))

    def sqrt_exact_center(self):
        r = sqrt_rational(self.value)
        assert r > 0
        return Dual(r, self.slope / (2*r))


def sqrt_rational(value):
    a, b = isqrt(value.numerator), isqrt(value.denominator)
    assert a*a == value.numerator and b*b == value.denominator
    return F(a,b)


def dot(a,b):
    return sum((left * right for left,right in zip(a,b,strict=True)),F(0))


def dual_sum(seq):
    out = Dual(F(0))
    for x in seq:
        out = out + x
    return out


def normalize_dual(z,u):
    arrival = [Dual(a,delta) for a,delta in zip(z,u,strict=True)]
    energy = dual_sum(x*x for x in arrival)
    if energy.value < FLOOR*FLOOR:
        denom = Dual(FLOOR)
    else:
        radius = energy.sqrt_exact_center()
        denom = max((radius,Dual(FLOOR)),key=lambda w: (w.value,w.slope))
    return tuple(x / denom for x in arrival)


def probe_dual(z,u,c):
    return dual_sum(Dual(v)*h for v,h in zip(c,normalize_dual(z,u),strict=True))


def sphere_points(rng, count):
    for i in range(count):
        pre = [F(rng.randint(-7,7),rng.randint(1,9)) for _ in range(3)]
        square = dot(pre,pre)
        yield tuple([2*x/(1+square) for x in pre]+[(1-square)/(1+square)])


def sqrt_enclosure(value, bits=224):
    base = 1 << bits
    low = F(isqrt((value.numerator*base*base)//value.denominator), base)
    hi = low if low*low == value else low + F(1,base)
    assert low*low <= value <= hi*hi
    return low,hi


def finite_secant(z,u,c,t,r):
    # Only directions in the other block are used when a fixed numerator is sampled.
    moved = tuple(a+t*b for a,b in zip(z,u,strict=True))
    low,hi = sqrt_enclosure(dot(moved,moved))
    low,hi = max(low,FLOOR),max(hi,FLOOR)
    init = dot(c,z) / max(r,FLOOR)
    vals = sorted(((dot(c,moved) / low - init) / t,(dot(c,moved) / hi - init) / t))
    return tuple(vals)


def generated(rng, unit, branch):
    radius = {"above": 3*FLOOR/2, "below": FLOOR/3, "at_positive": FLOOR, "at_negative": FLOOR,
              "at_tangent": FLOOR, "zero_below": F(0)}[branch]
    row = tuple(radius*x for x in unit)
    p = row[2:]
    direction = tuple(F(rng.randint(-8,8),rng.randint(1,9)) for _ in range(2))
    if branch == "at_positive":
        direction = p
    elif branch == "at_negative":
        direction = tuple(-a for a in p)
    elif branch == "at_tangent":
        direction = (-p[1],p[0])
    v = (F(rng.randint(-7,7),4),F(rng.randint(-7,7),4),F(0),F(0))
    return row,(F(0),F(0),*direction),v,radius


def directional_fixtures():
    counts, checks, nonsmooth = Counter(), Counter(), 0
    rng = Random(356283)
    branches = ("above","below","at_positive","at_negative","at_tangent","zero_below")
    for case, unit in enumerate(sphere_points(rng,768)):
        branch = branches[case % len(branches)]
        z,u,c,rad = generated(rng,unit,branch)
        assert dot(z,z) == rad*rad
        counts[branch] += 1
        numerator = dot(c,z)
        d = dot(z,u)
        if rad > FLOOR:
            right = left = -numerator*d/rad**3
        elif rad < FLOOR:
            right = left = F(0)
        else:
            right = -numerator*max(d,0)/FLOOR**3
            left = -numerator*min(d,0)/FLOOR**3
            assert (right != left) == (numerator*d != 0)
            nonsmooth += right != left
        f_right = probe_dual(z,u,c)
        f_left = probe_dual(z,tuple(-x for x in u),c)
        assert f_right.value == f_left.value == numerator/max(rad,FLOOR)
        assert f_right.slope == right and -f_left.slope == left
        checks["right_left_dual_derivatives"] += 2
        if rad > FLOOR:
            vjp = tuple(-numerator*coord/rad**3 for coord in z[2:])
            assert dot(vjp,u[2:]) == right
            for i in (2,3):
                z_basis = tuple(F(int(k==i)) for k in range(4))
                derivative = probe_dual(z,z_basis,c).slope
                assert derivative == vjp[i-2]
                checks["other_block_coordinate_probes"] += 1
        if case % 4 == 0:
            # Step and tolerance fixed on real-derived scales before these comparisons.
            # The narrow rational enclosure brackets the true nonlinear secant.
            for direction, expected in ((1,right),(-1,left)):
                t = direction * FLOOR/(2**23 * (1+sum(abs(i) for i in u)))
                lo,hi = finite_secant(z,u,c,t,rad)
                tolerance = F(1,2**13) * (1 + abs(numerator) / FLOOR**2 * (1+sum(abs(i) for i in u)))
                assert expected-tolerance <= lo <= hi <= expected+tolerance
                checks["rational_nonlinear_secant_brackets"] += 1
    return counts,checks,nonsmooth


def gradient_from_vector_jvp(z, v):
    # Four independent directional basis derivatives through the stock forward.
    return tuple(probe_dual(z,tuple(F(int(i==j)) for i in range(4)),v).slope for j in range(4))


def anchor_line_old_and_vjp(z,u,c,old_value):
    t = Dual(F(0),F(1))
    shifts = [Dual(a)+t*Dual(direction)-Dual(a) for a,direction in zip(z,u,strict=True)]
    return Dual(old_value)+dual_sum(Dual(v)*x for v,x in zip(c,shifts,strict=True))


def edit_fixtures():
    rng = Random(356107)
    nonzero = 0
    for k, unit in enumerate(sphere_points(rng,256)):
        r = FLOOR*2 if k%2 else FLOOR/2
        z = tuple(r*a for a in unit)
        v = tuple(F(rng.randint(-12,12),7) for _ in range(4))
        u = tuple(F(rng.randint(-12,12),7) for _ in range(4))
        left, right = (*v[:2],F(0),F(0)), (F(0),F(0),*v[2:])
        first,second = gradient_from_vector_jvp(z,left),gradient_from_vector_jvp(z,right)
        native = gradient_from_vector_jvp(z,v)
        assert native == tuple(a+b for a,b in zip(first,second,strict=True))
        diagonal = (*first[:2],*second[2:])
        cross = (*second[:2],*first[2:])
        if r < FLOOR:
            assert cross == (0,0,0,0)
        if any(cross):
            nonzero += 1
        blocked = tuple(a-b for a,b in zip(native,cross,strict=True))
        amplified = tuple(a+b for a,b in zip(native,cross,strict=True))
        assert blocked == diagonal
        assert amplified == tuple(a+2*b for a,b in zip(diagonal,cross,strict=True))
        assert native == tuple((a+b)/2 for a,b in zip(blocked,amplified,strict=True))
        value = probe_dual(z,(F(0),)*4,v).value
        for q in (native,blocked,amplified):
            replay = anchor_line_old_and_vjp(z,u,q,value)
            assert replay.value == value and replay.slope == dot(q,u)
    return nonzero


def main():
    branch_rows, checks, nonsmooth = directional_fixtures()
    nonzero = edit_fixtures()
    print(json.dumps({"generated_branch_rows":dict(branch_rows),**dict(checks),
        "clamp_rows_with_unequal_one_sided_derivatives":nonsmooth,"exact_add_drop_anchor_rows":256,
        "exact_add_drop_rows_with_active_cross_component":nonzero,"native_rows_used":0,
        "floor_rational":[FLOOR.numerator,FLOOR.denominator]},sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()
