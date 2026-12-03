"""Reconstruct every pre-score plan on frozen E659/E662 generated inputs."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import monotonic

import numpy as np

from parent_fixture_e659 import make_family, max_rss
import represented_e632 as geom
import represented_e663 as represented
from run_e663 import Budget


def profile(library):
    start=monotonic()
    engine=represented.Worker(library,Budget(start))
    audit=represented.Audit()
    rng=np.random.Generator(np.random.PCG64(659107))
    spent=worst=0.
    for f in range(128):
        source,_=make_family(rng,f)
        rectangle=np.zeros((2,*geom.FULL_SHAPE),dtype='<u2')
        for r,p in product(range(2),repeat=2):
            rectangle[r,:,geom.BANDS[geom.POSITIONS[p]],:]=source[r,:,p].reshape(8,7,geom.HIDDEN).transpose(1,0,2)
        fake=sha256(f'e663-generated-no-role|{f}'.encode('ascii')).hexdigest()
        begin=monotonic()
        plan=engine.prepare('assessment',fake,f'{f%8:03b}',rectangle,audit)
        elapsed=monotonic()-begin
        spent+=elapsed
        worst=max(worst,elapsed)
        del plan
    result=audit.seal('assessment')
    assert result['merged_states']==3736 and result['unmerged_states']==4340
    assert all(scope['pass'] for scope in result['engagement'].values())
    assert result['raw_wide_bands']==8 and result['weighted_wide_bands']==8
    output={'generated_layouts':256,'generated_families':128,'raw_qualification':result['engagement']['raw'],
            'weighted_qualification':result['engagement']['weighted'],'joint_qualification':result['engagement']['joint'],
            'generated_state_commitment':result['represented_state_plan_sha256'],
            'merged_support_histogram':result['merged_support_histogram'],
            'binary_depth_histogram':result['denominator_exponent_histogram'],
            'raw_wide_bands':result['raw_wide_bands'],'weighted_wide_bands':result['weighted_wide_bands'],
            'merged_states':result['merged_states'],'unmerged_states':result['unmerged_states'],
            'model_calls':0,'owner_roles_opened':0}
    timings={'state_generation_and_exact_plan_audit_s':spent,'worst_single_family_plan_s':worst,
             'conservative_128times_worst_family_s':128*worst,'wall_s':monotonic()-start,
             'process_peak_rss_bytes':max_rss(),'scope':'generated one-family-at-a-time pre-score state planning'}
    return output,timings


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--library',type=Path,required=True)
    p.add_argument('--timing',type=Path,required=True)
    a=p.parse_args()
    count,clock=profile(a.library)
    a.timing.write_text(json.dumps(clock,sort_keys=True,separators=(',',':'))+'\n')
    print(json.dumps(count,sort_keys=True,separators=(',',':')))
