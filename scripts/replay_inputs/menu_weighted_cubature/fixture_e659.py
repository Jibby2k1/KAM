"""Generated source-free parity and full E655 shape evaluation."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256, shake_256
from itertools import product
import json
from pathlib import Path
import resource
import sys
from time import monotonic

import numpy as np

import ray_bf16_e655 as oracle
from renderer_e659 import Budget, COLLISIONS, MAX_BAND, Stop, Worker


def rne32(x):
    bits=np.ascontiguousarray(x,dtype='<f4').view('<u4')
    return ((bits+0x7fff+((bits>>16)&1))>>16).astype('<u2')


def independent_metrics(h,d,payload,has_pair):
    a,b=list(map(oracle.unit_value,map(int,h))),list(map(oracle.unit_value,map(int,d)))
    raw=[y-x for x,y in zip(a,b,strict=True)]
    results=[sum(u*u for u in raw)]
    for i,words in enumerate(payload[:3],1):
        edit=[oracle.unit_value(int(z))-x for z,x in zip(words,a,strict=True)]
        results.extend((sum(u*v for u,v in zip(raw,edit,strict=True)),sum(v*v for v in edit),
                        sum((4*v-i*u)**2 for u,v in zip(raw,edit,strict=True))))
    if has_pair:
        results.append(sum((oracle.unit_value(int(x))-oracle.unit_value(int(y)))**2
                           for x,y in zip(*payload[3:],strict=True)))
    else:
        results.append(0)
    return results


def expect_fail(call):
    try:
        call()
    except Stop:
        return
    raise AssertionError('mutation unexpectedly passed')


def check_vector(worker,h,d,sign,expect_route=None):
    budget=Budget(120.,12)
    out=worker.render(h,d,sign,budget)
    audited=worker.audit(h,d,sign,out,budget)
    if expect_route is not None:
        assert audited.route==expect_route
    for j,(a,b) in enumerate(zip(map(int,h),map(int,d),strict=True)):
        assert tuple(map(int,out[:3,j]))==tuple(oracle.interpolate(a,b,t) for t in (1,2,3))
        if sign is not None:
            ref=oracle.midpoint_pair(a,b)
            ref=ref[::-1] if sign[j] else ref
            assert tuple(map(int,out[3:,j]))==ref
    assert [v<<(2*audited.base) for v in audited.numbers]==independent_metrics(h,d,out,sign is not None)
    return out,audited


def scalar_suite(worker):
    rng=np.random.Generator(np.random.PCG64(659119))
    cases=coords=wide=0
    # Adjacent exponent, carry, signed crossing, and heterogeneous within-range shapes.
    for base in (0,1,2,16,64,110,150,200,213):
        n=2048
        h,d=rng.integers(0,2,(2,n),dtype='<u2')*0x8000
        h|=rng.integers(base,base+41,n,dtype='<u2')*128+rng.integers(0,128,n,dtype='<u2')
        d|=rng.integers(base,base+41,n,dtype='<u2')*128+rng.integers(0,128,n,dtype='<u2')
        sign=rng.integers(0,2,n,dtype='u1')
        check_vector(worker,h,d,sign,'common-cxx')
        cases+=1
        coords+=n
    boundary=(0,1,2,126,127,128,129,255,256,0x7f7f,0x8000,0x8001,0xbf80,0x3f80,0x3f81,0xff7f)
    endpoints=list(product(boundary,repeat=2))
    absolute=rng.integers(0,0x7f80,(1024,2),dtype='<u2')
    signed=absolute | (rng.integers(0,2,absolute.shape,dtype='<u2')*0x8000)
    pairs=np.concatenate((np.array(endpoints,dtype='<u2'),signed))
    h,d=np.ascontiguousarray(pairs[:,0]),np.ascontiguousarray(pairs[:,1])
    sign=rng.integers(0,2,len(h),dtype='u1')
    out,audited=check_vector(worker,h,d,sign,'wide-python')
    cases+=1
    wide+=len(h)
    fail=out.copy()
    fail[1,0]=0x3f80
    expect_fail(lambda: worker.audit(h,d,sign,fail,Budget(15.,4)))
    expect_fail(lambda: worker.render(h,d,sign,Budget(15.,0)))
    h=np.array([0x3f80,0x3f81,0x3f82,0x8000,0],dtype='<u2')
    d=np.array([0x3f81,0x3f83,0x3f86,0,0x8000],dtype='<u2')
    sign=np.array([0,1,0,1,0],dtype='u1')
    out,audited=check_vector(worker,h,d,sign,'common-cxx')
    # A complementary but less-near pair must be rejected.
    fail=out.copy()
    fail[3:,2]=[h[2],d[2]]
    expect_fail(lambda: worker.audit(h,d,sign,fail,Budget(15.,4)))
    fail=out.copy()
    fail[0,0]^=0x1
    expect_fail(lambda: worker.audit(h,d,sign,fail,Budget(15.,4)))
    malformed=h.copy()
    malformed[0]=0x7f81
    expect_fail(lambda: worker.render(malformed,d,sign,Budget(15.,4)))
    bad_sign=sign.copy()
    bad_sign[0]=2
    expect_fail(lambda: worker.render(h,d,bad_sign,Budget(15.,4)))
    h=np.array([0,0x8000],dtype='<u2')
    d=np.array([0x8000,0],dtype='<u2')
    out,audited=check_vector(worker,h,d,None,'common-cxx')
    assert audited.evidence()['signed_zero_only']
    # Bound equality matters. Both 1/20 and 1/16 squared comparisons are inclusive.
    from renderer_e659 import ExactBand
    gate=ExactBand(0,(3200,640,128,128,1600,800,0,2560,2048,128,50),(0,0,0,0),'control',True)
    assert gate.evidence()['ray_qualified'] and gate.evidence()['balanced_qualified']
    return {'fixed_vectors':cases+2,'exact_common_coordinates':coords+7,'exact_wide_coordinates':wide,
            'mutated_nearest_and_complement_rejected':True,'hard_error_paths_replayed':True}


def make_family(rng,f):
    base=np.float32(.27)*rng.standard_normal((2,4,2,MAX_BAND),dtype=np.float32)
    noise=rng.standard_normal(base.shape,dtype=np.float32)
    for l,b in product(range(2),repeat=2):
        noise[l,:,b]*=np.float32(.039 if l==b else .012)
    host=np.empty((2,8,2,MAX_BAND),dtype='<u2')
    host[:,0::2]=rne32(base)
    host[:,1::2]=rne32(base+noise)
    if f in (0,32,64,96):
        host[0,0,0,0],host[0,1,0,0]=0x8001,0x3f81
    if f==1:
        host[1,0,1,0],host[1,1,1,0]=0,0x8000
    if f==2:
        host[1,0,0,:],host[1,1,0,:]=0x3f80,0x3f81
    packed=shake_256(f'E659-generated-polarity|{f}'.encode('ascii')).digest(2*8*MAX_BAND//8)
    signs=np.unpackbits(np.frombuffer(packed,dtype='u1'),bitorder='little').reshape(2,8,MAX_BAND)
    return host,signs


def monitor(stats,e):
    for label in ('ray_qualified','balanced_qualified','zero','signed_zero_only',
                  'endpoint_signed_zero_differences','endpoint_fallback_coordinates','negative_zero_interior_words'):
        stats[label]+=e[label]
    stats['groups']+=1
    for i,(a,b) in enumerate(COLLISIONS):
        stats[f'collision_{a}_{b}']+=int(e['collision_mask'] & (1<<i) != 0)
    for label in ('point_relative_square','orthogonal_relative_square','relative_jitter_square'):
        if not e['zero'] and e[label] is not None:
            for j,x in enumerate(e[label] if type(e[label]) is tuple else (e[label],)):
                y=(10**9*x.numerator+x.denominator-1)//x.denominator
                stats[f'{label}_{j}_ceiling_nano']=max(stats[f'{label}_{j}_ceiling_nano'],y)


def max_rss():
    value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform=='darwin' else value*1024


def full_census(worker, families, timing_path):
    assert families==128
    rng=np.random.Generator(np.random.PCG64(659107))
    time_budget=Budget(600.,16)
    totals={}; context_counts={}; stratum_counts={}
    clock=Counter(); worst=0.; measurements=[]
    parent=sha256()
    for f in range(families):
        start=monotonic()
        host,signs=make_family(rng,f)
        clock['generation_s']+=monotonic()-start
        family_time=0.
        for l,v,b in product(range(2),range(8),range(2)):
            h,d=host[l,v,b],host[l,v^1,b]
            s=signs[l,v] if l==b else None
            start=monotonic()
            out=worker.render(h,d,s,time_budget)
            done=monotonic()
            audited=worker.audit(h,d,s,out,time_budget)
            evidence=audited.evidence()
            measured=monotonic()
            elapsed=measured-start
            clock['render_s']+=done-start
            clock['audit_and_exact_guard_s']+=measured-done
            clock[audited.route+'_s']+=elapsed
            family_time+=elapsed
            ctx=f'{b}:{"menu" if l==b else "neutral"}'
            st=f'{f%8:03b}:{"menu" if l==b else "neutral"}'
            monitor(context_counts.setdefault(ctx,Counter()),evidence)
            monitor(stratum_counts.setdefault(st,Counter()),evidence)
            monitor(totals.setdefault(audited.route,Counter()),evidence)
            parent.update(memoryview(out))
            if (f,l,v,b) in ((0,0,0,0),(17,0,3,1),(64,1,6,0),(127,1,7,1)):
                assert [x<<(2*audited.base) for x in audited.numbers]==independent_metrics(h,d,out,s is not None)
                measurements.append(audited.route)
        worst=max(worst,family_time)
        assert max_rss()<2*1024**3
    elapsed=monotonic()-time_budget.start
    verify_synthetic_census(totals,context_counts,stratum_counts,time_budget.fallback_bands)
    common=sum(clock[k] for k in ('render_s','audit_and_exact_guard_s'))
    timing=dict(clock) | {'scope':'generated local single process', 'census_elapsed_s':elapsed,
                   'renderer_and_audit_s':common,'max_family_render_audit_s':worst,
                   '128_worst_family_render_audit_s':128*worst,'peak_rss_bytes':max_rss(),
                   'raw_remaining_pre_reserve_s_after_worst_family_projection':1440-128*worst,
                   'b8_remaining_mean_seconds_after_worst_family_projection':(1440-128*worst)/2944}
    timing_path.write_text(json.dumps(timing,sort_keys=True,separators=(',',':'))+'\n')
    return {'families':families,'untouched_case_shape':[2,8,2,7,4096],'groups':families*32,
            'raw_coordinates':families*32*MAX_BAND,'balanced_coordinates':families*16*MAX_BAND,
            'protected_data_opened':False,'exact_wide_fallback_bands':time_budget.fallback_bands,
            'ray_scope':dict(context_counts),'stratum_scope':dict(stratum_counts),
            'computational_lanes':dict(totals),'reply_sha256':parent.hexdigest(),
            'independent_full_band_integer_replays':measurements}


def verify_synthetic_census(totals,contexts,strata,wide):
    assert sum(t['groups'] for t in totals.values())==4096
    assert wide==totals['wide-python']['groups']
    assert {v['groups'] for v in contexts.values()}=={1024}
    assert {v['groups'] for v in strata.values()}=={256}
    assert all(not v['balanced_qualified'] for k,v in contexts.items() if k.endswith('neutral'))
    assert contexts['0:neutral']['ray_qualified']<1024  # Registered adjacent-lattice whole-band witness.


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--library',type=Path,default=Path(__file__).with_name('librender_e659.so'))
    p.add_argument('--full-timing',type=Path)
    opt=p.parse_args()
    runner=Worker(opt.library)
    output=scalar_suite(runner) if opt.full_timing is None else full_census(runner,128,opt.full_timing)
    print(json.dumps(output,sort_keys=True,separators=(',',':')))
