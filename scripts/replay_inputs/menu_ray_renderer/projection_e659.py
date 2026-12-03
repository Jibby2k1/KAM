"""Compare generated render allowance with an authenticated historical aggregate."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

E644='56d992cbaf3534f5c0f78b0663a2eb3175f054b63531f8a276cd7f6319c51981'


def project(timing,parent):
    keys=('model_load_and_fixed_setup_s','commissioning_capture_s','technical_replay_s',
          'worst_edited_score_b8_s','worst_compact_reduce_b8_s')
    load,capture,canary,score,reduce=(parent['engineering_timing'][k] for k in keys)
    worst=timing['128_worst_family_render_audit_s']
    assert all(0<v<1440 and math.isfinite(v) for v in (load,capture,canary,score,reduce,worst))
    overhead=load+2*capture+canary+worst
    return {'scope':'historical-E644 analog plus E659 generated renderer; no E655 GPU qualification',
            'historical_safe_sha256':E644,'older_match_cost_retained_alongside_e659':True,
            'fixed_analog_with_render_s':overhead,'aggregate_old_edited_plus_reduce_b8_s':score+reduce,
            'e655_guarded_hard_cap_b8':3072, 'e655_planned_b8':2944,
            'planned_analog_s_with_25pct_reserve':1.25*(overhead+2944*(score+reduce)),
            'hard_cap_analog_s_with_25pct_reserve':1.25*(overhead+3072*(score+reduce)),
            'remaining_mean_b8_s_at_hard_cap':(1440-overhead)/3072}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--timing',type=Path,required=True)
    p.add_argument('--e644-safe',type=Path,required=True)
    a=p.parse_args()
    raw=a.e644_safe.read_bytes()
    assert sha256(raw).hexdigest()==E644
    print(json.dumps(project(json.loads(a.timing.read_bytes()),json.loads(raw)),sort_keys=True,separators=(',',':')))
