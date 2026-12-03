"""Exact small weighted-stencil witnesses and the independent full B8 count replay."""

import argparse
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
from time import monotonic

import numpy as np

from cubature_e662 import Worker, band_reference, binary_masks, brackets, stencils
from fixture_e659 import make_family, max_rss
import ray_bf16_e655 as oracle
from renderer_e659 import Budget


def exact_state(x):
    return tuple(oracle.unit_value(w) for w in x)


def check_stencil(h,d,mode):
    cards=stencils(h,d,mode)
    mids=tuple(Q(x+y,2) for x,y in zip(exact_state(h),exact_state(d),strict=True))
    expected=sum(Q(dl*du,4) for _,_,dl,du in (brackets(a,b) for a,b in zip(h,d,strict=True)))
    assert len(cards)==len({z for _,z in cards}) and all(w>0 for w,_ in cards)
    assert sum(w for w,_ in cards)==1
    assert tuple(sum(w*oracle.unit_value(z[i]) for w,z in cards) for i in range(len(h)))==mids
    weighted_norm=sum(w*sum((v-a)**2 for v,a in zip(exact_state(z),mids,strict=True)) for w,z in cards)
    assert weighted_norm==expected
    def affine(z):
        return Q(7,3)+sum((-1)**i * Q(i+1,5)*v for i,v in enumerate(z))
    assert sum(w*affine(exact_state(z)) for w,z in cards)==affine(mids)
    return len(cards),expected


def tiny(worker):
    word=lambda x:oracle.FINITE_WORDS[int(Q(x)*(1<<133))]
    h,d=[word(Q(i,1024)) for i in range(1,8)],[word(1)]*7
    thresholds,ev=check_stencil(h,d,'threshold')
    binary,ev2=check_stencil(h,d,'binary')
    assert thresholds==8 and binary==4 and ev==ev2
    # One of these exact means has upper mass 1/8; equal weights need a count divisible by eight.
    for count in range(1,41):
        possible=any(Q(x,count)==Q(1,8) for x in range(count+1))
        assert possible==(count%8==0)
    assert binary_masks((Q(3,8),Q(1,8)))[0]=={0:Q(5,8),1:Q(1,4),3:Q(1,8)}
    # Repeated bits can share an exact whole-state, including with zero-activity bits.
    assert binary_masks((Q(3,4),))[0]=={0:Q(1,4),1:Q(3,4)}
    n=Budget(120.,8)
    hh=np.array(h,dtype='<u2')
    dd=np.array(d,dtype='<u2')
    a,b=worker.band(hh,dd,n),band_reference(hh,dd,n)
    assert (a.raw,a.expected_four,a.at_upper_four,a.switches,a.radii())==(
        b.raw,b.expected_four,b.at_upper_four,b.switches,b.radii())
    special=[0x8001,0x8000,0,0x0001,0x3f81,0x7f7f,0xff7f]
    pairs=list(product(special,repeat=2))
    h,d=list(zip(*pairs,strict=True))
    for mode in ('threshold','binary'):
        check_stencil(h,d,mode)
    return {'positive_exact_weights_and_affine_cancellation':True,'threshold_support':thresholds,
            'binary_support':binary,'dyadic_eighth_forces_equal_weight_multiple':True,
            'duplicate_binary_states_merged_by_exact_weight_sum':True,
            'signed_zero_subnormal_and_exponent_gap_pairs':len(pairs)}


def radius_census(agg, band):
    verify_nonzero=band.raw>0
    assert verify_nonzero and band.expected_four>=0 and band.at_upper_four>=0
    t,b=band.radii()
    for label,value in (('expected',band.expected_four),('threshold_max',t),('binary_max',b)):
        assert band.expected_four<=value
        agg[label+'_pass_groups']+=int(64*value<=band.raw)
        ceiling=(value*10**9+4*band.raw-1)//(4*band.raw)
        agg[label+'_worst_relative_sq_nano_ceiling']=max(agg[label+'_worst_relative_sq_nano_ceiling'],ceiling)
    agg['band_groups']+=1


def full(worker):
    rng=np.random.Generator(np.random.PCG64(659107))
    start=monotonic()
    budget=Budget(600.,16)
    range_by_layout={k:Counter() for k in ('early','late')}
    support={k:Counter() for k in ('common-threshold','binary-before-merging','binary-after-merging')}
    ref_replays=0
    for f in range(128):
        hosts,_=make_family(rng,f)
        for physical in range(2):
            axis=('early','late')[physical]
            threshold=set()
            for v in range(8):
                h,d=hosts[physical,v,physical],hosts[physical,v^1,physical]
                b=worker.band(h,d,budget)
                radius_census(range_by_layout[axis],b)
                threshold.update(b.thresholds())
                if (f,physical,v) in ((0,0,0),(21,0,1),(63,1,4),(127,1,7)):
                    other=band_reference(h,d,budget)
                    assert (b.raw,b.expected_four,b.at_upper_four,b.switches)==(
                        other.raw,other.expected_four,other.at_upper_four,other.switches)
                    ref_replays+=1
            common=len(threshold)+1
            merged,max_exponent=binary_masks(tuple(sorted(threshold)))
            for arm,count in zip(support,(common,max_exponent+1,len(merged)),strict=True):
                support[arm][count]+=1
        assert max_rss()<2*1024**3
    count_report={}
    for k,c in support.items():
        assert sum(c.values())==256
        total=sum(support_size*copies for support_size,copies in c.items())
        positions=sorted(c.elements())
        count_report[k]={'minimum':min(c),'maximum':max(c),'median_middle':[positions[127],positions[128]],
                         'exact_total_b8':total,'histogram':dict(sorted(c.items())),
                         'companion_640_b8_gate':total<=640,'separate_2432_b8_gate':total<=2432}
    assert ref_replays==4 and all(r['band_groups']==1024 for r in range_by_layout.values())
    outcome={'exact_menu_coordinates':58720256,'complete_fixed_b8_layouts':256,
             'support_scope': count_report,'radius_scope':range_by_layout,
             'reference_full_band_replays':ref_replays,'wide_fallback_bands':budget.fallback_bands,
             'support_gates_b8':{'e655_companion':640,'separate_endpoints_only':2432},
             'only_generated_data':True}
    timing={'elapsed_s':monotonic()-start,'peak_rss_bytes':max_rss(),'scope':'local one-process generated census'}
    return outcome,timing


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--library',type=Path,default=Path(__file__).with_name('libcubature_e662.so'))
    p.add_argument('--full-timing',type=Path)
    a=p.parse_args()
    worker=Worker(a.library)
    if a.full_timing is None:
        outcome=tiny(worker)
    else:
        outcome,timing=full(worker)
        a.full_timing.write_text(json.dumps(timing,sort_keys=True,separators=(',',':'))+'\n')
    print(json.dumps(outcome,sort_keys=True,separators=(',',':')))
