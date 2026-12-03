"""Independent exact role-crossed and RMS response examples."""

from fractions import Fraction as F
from itertools import product
from math import isqrt
from random import Random
import json


def response_interval(anchors, x, lip):
    return (max(y-lip*abs(x-t) for t,y in anchors), min(y+lip*abs(x-t) for t,y in anchors))


def crossed_interval(anchors, p, q, lip):
    p0,p1 = response_interval(anchors,p,lip)
    q0,q1 = response_interval(anchors,q,lip)
    cap = lip*abs(q-p)
    return max(q0-p1,-cap), min(q1-p0,cap)


def line_extension(points, lip):
    grid = sorted(set(points))
    assert all(x1 > x0 and abs(y1-y0) <= lip*(x1-x0) for (x0,y0),(x1,y1) in zip(grid,grid[1:]))

    def interpolate(x):
        if x <= grid[0][0]:
            return grid[0][1]
        for (x0,y0),(x1,y1) in zip(grid,grid[1:]):
            if x <= x1:
                return y0+(y1-y0)*(F(x-x0)/F(x1-x0))
        return grid[-1][1]

    return interpolate


def exact_extreme(anchors, p, q, lip, delta):
    l0,_ = response_interval(anchors,p,lip)
    l1,_ = response_interval(anchors,q,lip)
    value = max(l0,l1-delta)
    f = line_extension((*anchors,(p,value),(q,value+delta)),lip)
    assert all(f(x) == y for x,y in anchors) and f(q)-f(p) == delta
    return f


def brute_cases():
    random = Random(643117)
    checked = clip_active = 0
    for _ in range(160):
        lip = random.randrange(1,4)
        walk = {0:0}
        for i in range(-7,8):
            walk[i] = (walk[i-1] if i > -7 else 0)+random.randint(-lip,lip)
        observed = random.sample(list(range(-7,8)),random.randrange(1,9))
        anchors = tuple((x,walk[x]) for x in observed)
        p,q = random.randint(-9,9),random.randint(-9,9)
        lp,up = response_interval(anchors,p,lip)
        lq,uq = response_interval(anchors,q,lip)
        feasible = [v-u for u,v in product(range(lp,up+1),range(lq,uq+1)) if abs(v-u) <= lip*abs(p-q)]
        out = crossed_interval(anchors,p,q,lip)
        assert (min(feasible),max(feasible)) == out
        clip_active += out != (lq-up,uq-lp)
        for delta in set((*out,F(out[0]+out[1],2))):
            f = exact_extreme(anchors,p,q,lip,delta)
            at = tuple(F(x,3) for x in range(-30,31))
            assert all(abs(f(x)-f(y)) <= lip*abs(x-y) for x,y in zip(at,at[1:]))
            checked += 1
    assert clip_active > 0
    return {'integer_exhaustive_crossed_envelopes':160, 'mutual_missing_distance_strictly_tightens':clip_active,
            'exact_endpoint_or_midpoint_extensions_checked':checked}


def crossed_control():
    anchors = ((0,0),(1,1),(2,1),(3,0))
    # The matched factual endpoints are distinct. Each recipient starts at
    # score zero and moves one unit toward the other recipient.
    p,q = -1,4
    assert crossed_interval(anchors,p,q,1) == (-2,2)
    low = exact_extreme(anchors,p,q,1,-2)
    high = exact_extreme(anchors,p,q,1,2)

    def effects(f):
        r00,r01,r10,r11 = (f(1)-f(0),f(-1)-f(0),f(4)-f(3),f(2)-f(3))
        direction = F(r00-r01+r10-r11,2)
        step = F(r00-r10+r01-r11,2)
        assert r00 == r11 == 1 and r00-r11 == direction + step
        return direction,step

    assert effects(low) == (-1,1) and effects(high) == (1,-1)
    extra = (*anchors,(-2,2))
    assert crossed_interval(extra,p,q,1) == (-2,0)
    assert crossed_interval(((0,0),),3,4,1) == (-1,1)
    return {'same_observed_equal_dose_diagonal': [1,1], 'two_possible_balanced_direction_effects': [-1,1],
            'extra_anchor_shrunk_cross_difference': [-2,0], 'mutual_lipschitz_clip': [-1,1]}


def exact_sqrt(z):
    num,den = isqrt(z.numerator),isqrt(z.denominator)
    assert num*num == z.numerator and den*den == z.denominator
    return F(num,den)


def normalized_readout(x,y,epsilon):
    return F(x)/exact_sqrt(F(x*x+y*y+epsilon))


def norm_control():
    shifts = {}
    for epsilon,t,want in ((F(0),F(3,4),F(1,5)),(F(9,16),F(15,16),F(4,25))):
        shifts[str(epsilon)] = []
        a,b = exact_sqrt(1+epsilon),exact_sqrt(1+t*t+epsilon)
        for x,y in ((1,0),(-1,0)):
            assert x*x+y*y == 1 and y*t == 0
            shift = normalized_readout(x,y+t,epsilon)-normalized_readout(x,y,epsilon)
            assert shift == -x*t*t/(a*b*(a+b)) == -x*want
            shifts[str(epsilon)].append(str(shift))
    hi,lo,L = F(1),F(100,101),101
    assert hi/lo == F(101,100) and L*(hi-lo) == 1
    return {'exact_equal_tangent_edit_norm_at_epsilon_zero': '3/4', 'opposite_normalized_readout_changes_by_epsilon': shifts,
            'one_percent_saturating_scalar_dose_error_at_slope_101':1}


if __name__ == '__main__':
    print(json.dumps({'generated_only':True,'rational_bound_replay':brute_cases(),
                      'crossed_control':crossed_control(),'normalization_and_dose':norm_control()},
                      sort_keys=True,separators=(',',':')))
