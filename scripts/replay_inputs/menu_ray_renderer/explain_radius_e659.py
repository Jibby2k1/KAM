"""Post-run generated-only audit of the necessary endpoint-fallback energy bound."""

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from fixture_e659 import make_family, MAX_BAND
import ray_bf16_e655 as oracle
from renderer_e659 import Budget, Worker


def endpoint_energy(h,d,mask,base,runtime):
    if runtime=='common-cxx':
        def aligned(fr):
            exponent=np.maximum(((fr>>7)&255).astype(np.int64)-1,0)
            mantissa=((fr&127)+128*((fr&0x7f80)!=0)).astype(np.int64)
            distance=exponent-base
            assert np.all((distance>=0)|(mantissa==0))
            result=mantissa << np.maximum(distance,0)
            return np.where(fr&0x8000,-result,result)
        delta=aligned(d[mask])-aligned(h[mask])
        max_delta=int(np.abs(delta).max(initial=0))
        if max_delta**2*len(delta) < 2**63:
            return int(delta @ delta)
    return sum((oracle.unit_value(int(b))-oracle.unit_value(int(a)))**2
               for a,b in zip(h[mask],d[mask],strict=True)) >> (2*base)


def qnanovalue(value):
    return [value.numerator*10**9//value.denominator,
            -(-value.numerator*10**9//value.denominator)]


def reproduce(library):
    rng=np.random.Generator(np.random.PCG64(659107))
    budget=Budget(600.,16)
    runner=Worker(library)
    stats={k:Counter() for k in ('early-menu','late-menu')}
    energy={k:[] for k in stats}
    nonfallback={k:[] for k in stats}
    for family in range(128):
        hosts,signs=make_family(rng,family)
        for band in range(2):
            tag=('early-menu','late-menu')[band]
            for view in range(8):
                h,d=hosts[band,view,band],hosts[band,view^1,band]
                s=signs[band,view]
                out=runner.render(h,d,s,budget)
                audit=runner.audit(h,d,s,out,budget)
                fallback=((out[3]==h)&(out[4]==d))|((out[4]==h)&(out[3]==d))
                raw=audit.numbers[0]
                jitter_four=audit.numbers[-1]
                assert raw>0 and len(h)==MAX_BAND
                project=endpoint_energy(h,d,fallback,audit.base,audit.route)
                assert 0<=project<=jitter_four<=raw
                lower,rest=Fraction(project,4*raw),Fraction(jitter_four-project,4*raw)
                energy[tag].append(lower)
                nonfallback[tag].append(rest)
                stats[tag]['bands']+=1
                stats[tag]['full_radius_misses']+=(64*jitter_four>raw)
                stats[tag]['fallback_energy_alone_fails']+=(64*project>raw)
                stats[tag]['other_coordinates_alone_fail']+=(64*(jitter_four-project)>raw)
    for k,rows in stats.items():
        assert rows['bands']==1024
        rows['fallback_relative_sq_min_nano_interval']=qnanovalue(min(energy[k]))
        rows['fallback_relative_sq_max_nano_interval']=qnanovalue(max(energy[k]))
        rows['other_relative_sq_min_nano_interval']=qnanovalue(min(nonfallback[k]))
        rows['other_relative_sq_max_nano_interval']=qnanovalue(max(nonfallback[k]))
    return {'scope':'post-run generated-only explanation; no threshold changes',
            'endpoint_fallback_fraction_gate_for_jitter':[1,64],
            'exact_squared_relative_radius_failure_partition':stats}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--library',type=Path,default=Path(__file__).with_name('librender_e659.so'))
    a=p.parse_args()
    print(json.dumps(reproduce(a.library),sort_keys=True,separators=(',',':')))
