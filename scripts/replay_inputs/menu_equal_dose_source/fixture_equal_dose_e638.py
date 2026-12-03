"""Independent exact/generated witnesses for E638 dose and direction controls."""

from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json

import numpy as np

import equal_dose_e638 as e


def words(values):
    result = e.round16(np.asarray(values, dtype='<f4'))
    assert result is not None
    return result


def rational_words(packed):
    # Expand each recorded BF16 payload and derive exact fractions independently
    # using the host language's IEEE value conversion.
    x = (packed.astype('<u4') * np.uint32(65536)).view('<f4')
    return tuple(F(float(v)) for v in x)


def diff(a, b):
    return tuple(x-y for x, y in zip(rational_words(a), rational_words(b), strict=True))


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def verify(result, hosts, donors, maps):
    assert result.status == 'matched-positive'
    orig = tuple(diff(d, h) for h, d in zip(hosts, donors, strict=True))
    ideal_energy = min(dot(x,x) for x in orig)
    integer_cap = ideal_energy * (2**266)
    assert integer_cap.denominator == 1 and result.target_percent in e.TARGET_PERCENTS
    assert result.target_squared == (int(integer_cap)*result.target_percent**2)//10000
    target = F(result.target_squared, 2**266)
    vectors = []
    for i, row in enumerate(result.writes):
        for j, write in enumerate(row):
            vector = diff(write.words, hosts[i])
            raw = orig[i]
            if j:
                idx, signs = maps[j-1]
                raw = tuple(raw[n]*int(signs[k]) for k,n in enumerate(idx))
            squared, inner = dot(vector, vector), dot(vector, raw)
            assert squared == F(write.squared, 2**266) and 0 < squared <= target <= ideal_energy
            assert 10000*target <= 10201*squared
            assert inner > 0 and 2500*inner**2 >= 2401*squared*dot(raw,raw)
            assert 0 < write.alpha <= e.DEN
            vectors.append(squared)
    assert 10000*max(vectors) <= 10201*min(vectors)
    return len(vectors)


def exact_codes():
    values = np.asarray((0, 0x8000, 1, 0x8001, 0x7f7f, 0xff7f, 0x3f80, 0xbf80,
                         0x3f81, 0x0080, 0x7a31, 0x8023), dtype='<u2')
    independent = rational_words(values)
    count = 0
    for turn in range(len(values)):
        other = np.roll(values, turn)
        a, b = e.parts(values), e.parts(other)
        vals = rational_words(other)
        assert F(e.exact_inner(a,b), 2**266) == dot(independent, vals)
        assert F(e.exact_squared(a,b), 2**266) == sum((x-y)**2 for x,y in zip(independent,vals,strict=True))
        count += 2
    return count


def canary_rows(seed, cases):
    rng = np.random.Generator(np.random.PCG64(seed))
    size = 4096
    for i in range(cases):
        host = tuple(words(rng.normal(0,.27,size)) for _ in range(2))
        scales = (.039,.0083) if i%2 == 0 else (.0083,.039)
        donors = tuple(words(e.expand(h)+rng.normal(0,a,size)) for h,a in zip(host,scales,strict=True))
        names = f'generated-pair-{i}' if seed == 638169 else f'generated-confirm-{seed}-{i}'
        maps = e.maps_for('assessment', sha256(names.encode()).hexdigest(), 45+i%14)
        yield host, donors, maps


def min_only_calibration():
    prior = [e._match_fixed_schedule(h, d, maps, (100,)).status for h,d,maps in canary_rows(638169, 12)]
    counts = {'pairs': len(prior), 'matched': prior.count('matched-positive')}
    assert counts == {'pairs':12,'matched':10}
    return counts


def fixed_schedule_confirmation():
    counts = {'pairs': 0, 'issued_writes': 0, 'fallback_direction_searches': 0, 'rendered_trials': 0}
    by_target = {str(i): 0 for i in e.TARGET_PERCENTS}
    for host, donors, maps in canary_rows(638771, 24):
        one = e.match_pair(host, donors, maps)
        other = e.match_pair(host[::-1], donors[::-1], maps)
        counts['issued_writes'] += verify(one, host, donors, maps)
        assert one.status == other.status and one.target_squared == other.target_squared
        for l, arm in product(range(2), range(3)):
            a,b = one.writes[l][arm], other.writes[1-l][arm]
            assert a.alpha == b.alpha and a.squared == b.squared and np.array_equal(a.words,b.words)
        counts['pairs'] += 1
        counts['fallback_direction_searches'] += one.searches
        counts['rendered_trials'] += one.evaluations
        by_target[str(one.target_percent)] += 1
    return counts | {'selected_target_percent': by_target}


def fail_closed_cases():
    size = 64
    base = np.zeros(size, dtype='<f4')
    x0, x1, d0, d1 = [base.copy() for _ in range(4)]
    x0[0], d0[0], x1[0], d1[0] = 1, 1+1/128, 2, 2+1/64
    host, donors = tuple(map(words,(x0,x1))), tuple(map(words,(d0,d1)))
    maps = e.maps_for('commissioning', 'c'*64, 45, width=size)
    result = e.match_pair(host, donors, maps)
    assert result.status == 'no-admitted-prespecified-match' and result.searches > 0
    assert all(w.squared == w.alpha == 0 and np.array_equal(w.words, host[j])
               for j, arr in enumerate(result.writes) for w in arr)
    # Exhaust the short sample of this fixed positive-ray lattice and verify the
    # full endpoint magnitudes differ. No positive candidate on layout 1 is below cap.
    larger = e.Ray(host[1], donors[1])
    steps = np.linspace(0,e.DEN,257,dtype=int)
    energies = tuple(larger.at(int(i)).squared for i in steps)
    assert tuple(sorted(energies)) == energies
    assert set(energies) == {0, result.raw_squared[1]} and result.raw_squared[1] > result.target_squared
    tiny_host = words(base)
    tiny_donor = tiny_host.copy()
    tiny_donor[0] = 1
    tiny = e.match_pair((tiny_host,host[1]), (tiny_donor,donors[1]), maps)
    assert tiny.target_squared == 1 and tiny.status == 'no-admitted-prespecified-match'
    noop = e.match_pair((host[0],host[1]), (host[0],donors[1]), maps)
    assert noop.status == 'zero-original-cap' and noop.evaluations == 0
    altered = host[0].copy()
    altered[1] = 0x8000
    try:
        e.match_pair(host, (altered, donors[1]), maps)
    except e.Stop as error:
        assert str(error) == 'original-zero-energy-requires-identical-bf16-payload'
    else:
        raise AssertionError('signed-zero payload was not rejected')
    bad = donors[0].copy()
    bad[2] = 0x7f80
    try:
        e.match_pair(host, (bad, donors[1]), maps)
    except e.Stop as error:
        assert str(error) == 'finite-complete-bf16-word-row'
    else:
        raise AssertionError('nonfinite payload was not rejected')
    # Equal induced norm need not retain the originally proposed angle.
    h = words([0,0])
    chosen = words([1,0])
    ideal = words([1,1])
    a,b,c = tuple(map(e.parts,(h,chosen,ideal)))
    assert not e.exact_direction_match(b,a,c,a,e.exact_squared(b,a),e.exact_squared(c,a))
    return {'positive_lattice_intersection_not_guaranteed': True, 'bf16_subnormal_unmatchable_pair': True,
            'simultaneous_noops_on_failure': True, 'exact_zero_preserved': True,
            'signed_zero_payload_mismatch_rejected': True, 'nonfinite_payload_rejected': True,
            'wrong_angle_can_fail_after_positive_norm': True}


def confounds():
    # Same input direction and dose, different linear continuation sensitivity.
    u = (F(1),F(0))
    recipients = ((F(2),F(0)),(F(1),F(0)))
    assert dot(u,u) == 1 and dot(recipients[0],u)-dot(recipients[1],u) == 1
    # A sufficiently steep common scalar response can magnify the permitted 1% mismatch.
    high, low = F(1),F(100,101)
    assert high/low == F(101,100) and 101*(high-low) == 1
    return {'equal_direction_and_norm_unequal_recipient_effect': str(dot(recipients[0],u)-dot(recipients[1],u)),
            'one_percent_norm_mismatch_can_change_steep_common_readout_by': str(101*(high-low))}


if __name__ == '__main__':
    report = {'generated_only': True, 'extreme_bf16_exact_rational_checks': exact_codes(),
              'strict_min_only_development': min_only_calibration(),
              'fresh_generated_common_dose_confirmation': fixed_schedule_confirmation(), 'bounded_edge_cases': fail_closed_cases(),
              'identifiability_counterexamples': confounds()}
    print(json.dumps(report,sort_keys=True,separators=(',',':')))
