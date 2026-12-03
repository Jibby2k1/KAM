"""Independent rational checks for the prospective crossed-recipient protocol."""

from collections import Counter
from fractions import Fraction as F
from itertools import product
import json

import numpy as np

import cross_bf16_e649 as crossed
import equal_dose_e638 as base


def words(v):
    result = base.round16(np.asarray(v,dtype='<f4'))
    assert result is not None
    return result


def rational(words_bf16):
    decoded = (words_bf16.astype('<u4')*np.uint32(65536)).view('<f4')
    return tuple(F(float(v)) for v in decoded)


def diff(a,b):
    return tuple(x-y for x,y in zip(a,b,strict=True))


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def independent_render(host,source_host,source_donor,alpha):
    def f32(v):
        return np.float32(float(v))

    h, old, new = tuple(map(rational,(host,source_host,source_donor)))
    # Float32 multiplication and addition have separate materialized roundings.
    delta = tuple(f32(f32(n-o)*np.float32(alpha/crossed.DEN)) for o,n in zip(old,new,strict=True))
    return words([f32(f32(x)+u) for x,u in zip(h,delta,strict=True)])


def verify(pair,hosts,donors,*,box=False):
    raw = [diff(rational(d),rational(h)) for h,d in zip(hosts,donors,strict=True)]
    energies = [dot(a,a) for a in raw]
    assert tuple(n*(2**266) for n in energies) == pair.raw_squared
    if pair.status != 'matched-positive':
        for col in pair.columns:
            assert col.alpha == col.chord_squared == 0
            assert all(w.squared == 0 and np.array_equal(w.words,h) for h,w in zip(hosts,col.issued,strict=True))
        return 0
    assert 0 < pair.target_squared <= min(pair.raw_squared)
    assert pair.target_squared == min(pair.raw_squared)*pair.target_percent**2//10000
    target = F(pair.target_squared,2**266)
    count = 0
    norms = []
    for j,col in enumerate(pair.columns):
        realized = []
        assert 0 < col.alpha <= crossed.DEN
        for r,cell in enumerate(col.issued):
            candidate = independent_render(hosts[r],hosts[j],donors[j],col.alpha)
            assert np.array_equal(cell.words,candidate)
            dv = diff(rational(cell.words),rational(hosts[r]))
            m,k = dot(dv,dv),dot(dv,raw[j])
            norms.append(m)
            assert m == F(cell.squared,2**266) and k == F(cell.intended_inner,2**266)
            assert 0 < m <= target and 10000*target <= 10201*m
            assert k > 0 and 2500*k*k >= 2401*m*energies[j]
            realized.append(dv)
            count += 1
        gap = diff(*realized)
        assert dot(gap,gap) == F(col.chord_squared,2**266) and 25*dot(gap,gap) <= target
    assert 10000*max(norms) <= 10201*min(norms)
    if box:
        assert pair.columns[0].alpha == pair.columns[1].alpha
    return count


def ordinary():
    rng = np.random.Generator(np.random.PCG64(649637))
    counts,targets = Counter(),Counter()
    writes = 0
    for i in range(24):
        h = tuple(words(rng.normal(0,.27,4096)) for _ in range(2))
        scale = (.039,.0083) if i%2 == 0 else (.0083,.039)
        d = tuple(words(base.expand(x)+rng.normal(0,s,4096)) for x,s in zip(h,scale,strict=True))
        real = crossed.four_way(h,d)
        swap = crossed.four_way(h[::-1],d[::-1])
        counts[real.status] += 1
        targets[str(real.target_percent)] += 1
        writes += verify(real,h,d)
        assert (real.status,real.target_percent,real.target_squared) == (swap.status,swap.target_percent,swap.target_squared)
        for j,r in product(range(2),repeat=2):
            a,b = real.columns[j],swap.columns[1-j]
            assert a.alpha == b.alpha and np.array_equal(a.issued[r].words,b.issued[1-r].words)
    assert counts['matched-positive'] > 0
    return {'groups':sum(counts.values()),'states':dict(counts),'target_histogram':dict(targets),
            'independent_shared_column_render_checks':writes}


def boundaries():
    h,d = (words([0,0,1]),words([0,0,2])),(words([1,0,1]),words([0,1,2]))
    outcome = crossed.four_way(h,d)
    assert verify(outcome,h,d,box=True) == 4 and outcome.status == 'matched-positive'
    assert all(c.chord_squared == 0 for c in outcome.columns)
    h,d = (words([1,0]),words([2,0])),(words([1+1/128,0]),words([2+1/64,0]))
    blocked = crossed.four_way(h,d)
    assert blocked.status == 'renderer-miss' and verify(blocked,h,d) == 0
    assert crossed.four_way(h,(h[0],d[1])).status == 'zero-original-cap'
    bad = h[0].copy()
    bad[1] = 0x8000
    try:
        crossed.four_way(h,(bad,d[1]))
    except base.Stop as error:
        assert str(error) == 'zero-original-signed-bits-mismatch'
    else:
        raise AssertionError('unequal signed zero was incorrectly accepted')
    # A synthetic candidate may meet both individual cosine/norm guards while
    # failing the extra constraint on the physical difference between recipients.
    unit = 2**266
    h0, raw = words([0,0]), words([100,0])
    ray = crossed.Transport((h0,h0),h0,raw,10000*unit)
    one = crossed.Issued(words([99,14]),9997*unit,9900*unit)
    other = crossed.Issued(words([99,-14]),9997*unit,9900*unit)
    both = crossed.Column(crossed.DEN,(one,other),784*unit)
    assert all(10000*10000*unit <= 10201*w.squared and 2500*w.intended_inner**2 >= 2401*ray.raw*w.squared
               for w in both.issued)
    assert not ray.accepted(both,10000*unit)
    return {'exact_equal_chord_zero':True,'incompatible_lattice_four_hosts_unchanged':True,
            'source_zero_four_hosts_unchanged':True,'signed_zero_refused':True,
            'individual_angle_dose_pass_can_fail_cross_chord':True}


def contrasts(y):
    a,b,c,d = y[0][0],y[0][1],y[1][0],y[1][1]
    return ((a-b+c-d)/2,(a+b-c-d)/2,(a-b-c+d)/2)


def exact_decomposition():
    def f(x,y):
        return x*y+x*x

    hosts = ((F(1),F(0)),(F(0),F(1)))
    nominal = ((F(1),F(0)),(F(0),F(1)))
    rendered = ((nominal[0],(F(1,16),F(1))),((F(1),F(-1,16)),nominal[1]))
    tables = [([None,None],[None,None]) for _ in range(5)]
    for r,j in product(range(2),repeat=2):
        x,y = hosts[r]
        g = (2*x+y,x)
        u,v = rendered[r][j]
        move = f(x+u,y+v)-f(x,y)
        lin = dot(g,nominal[j])
        offset = dot(g,diff(rendered[r][j],nominal[j]))
        residue = move-dot(g,rendered[r][j])
        assert lin+offset+residue == move
        for table,value in zip(tables,(move,lin,offset,residue,lin+offset+residue),strict=True):
            table[r][j] = value
    full,lin,rounding,nonlinear,full2 = tuple(map(contrasts,tables))
    assert full == full2 == tuple(sum(c) for c in zip(lin,rounding,nonlinear,strict=True))
    m = tables[0]
    assert m[0][0]-m[1][1] == full[0]+full[1]
    return {'full_D_H_I':list(map(str,full)),'nominal_linear_D_H_I':list(map(str,lin)),
            'linear_renderer_offset_D_H_I':list(map(str,rounding)), 'nonlinear_remainder_D_H_I':list(map(str,nonlinear))}


if __name__ == '__main__':
    print(json.dumps({'generated_only':True,'full_shape':ordinary(),'guard_edges':boundaries(),
                      'exact_rational_secant':exact_decomposition()},sort_keys=True,separators=(',',':')))
