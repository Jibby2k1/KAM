"""Independent exact-rational checks of layered factorial accounting and witnesses."""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json
from random import Random


def contrast(row):
    return sum(weight * state for weight,state in zip((1,-1,-1,1),row,strict=True))


def add(x,y):
    return tuple(a+b for a,b in zip(x,y,strict=True))


def subtract(x,y):
    return tuple(a-b for a,b in zip(x,y,strict=True))


def telescopes(rng):
    counts = Counter()
    for _ in range(192):
        layers = 8
        view_count = 4
        # Each state has three coordinates. Transpose to audit independently per coordinate.
        states = [[tuple(Q(rng.randrange(-12,13),rng.randrange(1,6)) for _ in range(3))
                   for _ in range(view_count)] for _ in range(layers)]
        offsets = [[Q(rng.randrange(-12,13),rng.randrange(1,6)) for _ in range(view_count)]
                   for _ in range(layers)]
        coef = (Q(2,3),Q(-7,4),Q(11,7))
        readout = [[sum(c*q for c,q in zip(coef,v,strict=True))+Q(5,3) for v in stage] for stage in states]
        coords = [tuple(map(contrast,zip(*stage,strict=True))) for stage in states]
        for i in range(layers):
            assert contrast(readout[i]) == sum(c*v for c,v in zip(coef,coords[i],strict=True))
            counts['fixed_shared_affine_readout'] += 1
            for j in range(i,layers):
                steps = [tuple(map(contrast, zip(*(subtract(v,u) for u,v in zip(states[k],states[k+1],strict=True)),strict=True)))
                         for k in range(i,j)]
                summed = tuple(sum(lane) for lane in zip((Q(0),)*3,*steps,strict=True))
                assert add(coords[i],summed) == coords[j]
                counts['ordered_range_telescope'] += 1
            if i==0:
                continue
            for a,b in product(range(3),repeat=2):
                delta = [tuple(w-v for v,w in zip(past,now,strict=True))
                         for past,now in zip(states[i-1],states[i],strict=True)]
                gauged = [[w+offsets[i][view]-v-offsets[i-1][view] for v,w in zip(past,now,strict=True)]
                          for view,(past,now) in enumerate(zip(states[i-1],states[i],strict=True))]
                assert contrast([z[a]-z[b] for z in delta]) == contrast([z[a]-z[b] for z in gauged])
                counts['independent_view_and_stage_pair_margin_gauges'] += 1
    return counts


def witnesses():
    examples = [Q(n,5) for n in range(-13,14)]
    q = (Q(0),Q(0),Q(0),Q(1))
    minus = tuple(-a for a in q)
    assert contrast(q)==1 and contrast(add(q,minus))==0
    same_readout = 0
    for scale in examples:
        if scale<=0:
            continue
        y = tuple(scale*z for z in q)
        assert tuple((z/scale)**2 for z in y)==tuple(z*z for z in q)
        assert abs(contrast(y))==scale
        same_readout += 1
    for interaction,benefit in product(examples,repeat=2):
        y = (0,0,benefit-interaction,benefit)
        assert contrast(y)==interaction and y[3]-y[1]==benefit
    additive = (0,1,1,2)
    assert contrast(additive)==0 and contrast(tuple(x*x for x in additive))==2
    up,down = (0,0,0,1),(-1,-1,-1,0)
    assert contrast(up)==contrast(down)==1
    assert up[3]**2-up[1]**2==1 and down[3]**2-down[1]**2==-1
    return {'compensated_readout_scalings':same_readout,'arbitrary_contrast_and_gain_pairs':len(examples)**2,
            'cancellation_and_fixed_square_exact_witnesses':3}


if __name__=='__main__':
    print(json.dumps({'passed': True,'coefficient_arithmetic': 'exact rational',
                      'seed': 214731,**telescopes(Random(214731)),**witnesses()},sort_keys=True,indent=2))
