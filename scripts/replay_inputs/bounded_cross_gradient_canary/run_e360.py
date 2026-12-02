"""Generated qualification and matched training for the E356 auxiliary derivative test."""
from argparse import ArgumentParser
from collections import Counter
from importlib import import_module
from statistics import median
from math import isfinite
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from step_e360 import ACTIVE, ARMS, exact, need, prepare, train_step


HERE=Path(__file__).resolve().parent
STUDY='kam-e360-bounded-cross-normalization-v1'
PROTOCOL='4bbf77e3d34f1aa4025e4fd4556b697f3a829fca41ab42b4c603b32496b1ba01'
E349_STAGE='65eccf90dddb006e49d12b505199b92db31432ae02f3550ac3980059bc610338'
E340_DEVELOPMENT='cd62eff5032258f22f7f11254e3e640fa56ddcfe2d2ee5d8c5a25b231f05e44e'
CONTROL_MAP=dict(zip(ARMS,('native_teacher','balanced','reversed'),strict=True))


def context(args):
    import hashlib

    def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
    need(sha(HERE/'PROSPECTIVE_E360.md')==PROTOCOL,'frozen_E356_protocol_changed')
    root=args.e349_stage.resolve()
    digest=root/'E349_L4.sha256'
    need(sha(digest)==E349_STAGE,'exact_replay_parent_stage_changed')
    for entry in digest.read_text().splitlines():
        pin,name=entry.split(maxsplit=1)
        item=root/name
        need(item.resolve().parent==root and sha(item)==pin,'frozen_parent_code_changed')
    sys.path.insert(0,str(root))
    previous=import_module('replay_e349')
    need(Path(previous.__file__).resolve()==root/'replay_e349.py','parent_context_module_shadowed')
    parent,source,policy,c,prepared,runtime=previous.parent_context(args)
    return previous,parent,source,policy,c,prepared,runtime


def try_canary(args,previous,parent,source,balance,c,prepared,runtime,start):

    tape_seed=360139
    init_seed=360151
    from source_e340 import all_seed_values
    historical=all_seed_values([c.lock,c.inherited,c.model_plan])
    need(not {tape_seed,init_seed} & historical and tape_seed!=init_seed, 'generated_E360_rng_role_overlap')
    from step_e340 import build_generated_tapes
    lock=dict(c.lock,generated_canary_seed=tape_seed,source_domain='kam-e360-generated-only-v1')
    tape=build_generated_tapes(c.source,c.adaptive,c.inherited,c.geometric,lock,'generated_canary',tape_seed)
    size=c.lock['batch_episodes']
    x,y,t=(v.to('cuda') for v in tape.fields()[:3])
    warm=c.lock['admission']['canary_warm_updates']
    count=c.lock['admission']['canary_timed_updates']
    need(len(x)==size*(warm+count),'canary_generated_tape_shape_changed')
    torch.cuda.reset_peak_memory_stats()
    lanes={}
    for arch in c.lock['architectures']:
        base=c.prior.model(c.model_plan,init_seed,arch,'cuda').train()
        reference=c.prior.optimize(c.model_plan,base,'cuda')
        for arm in ARMS:
            m=c.prior.model(c.model_plan,init_seed,arch,'cuda').train()
            opt=c.prior.optimize(c.model_plan,m,'cuda')
            counters=balance.CounterAudit()
            trace,rel,strengths,cross_ratios,separations=[],[],[],[],[]
            times=[]
            causal_pairs=0

            for i in range(warm+count):
                b=tuple(v[i*size:(i+1)*size] for v in (x,y,t))
                if i<2:
                    with torch.no_grad():
                        rpred,rfeature,_=c.reader.predictor(m,b[0],b[1],c.adaptive)
                        changed=b[1].clone()
                        changed[:,2]+=16.
                        altered,altered_feature,_=c.reader.predictor(m,b[0],changed,c.adaptive)
                        need(exact(rpred[:,:3],altered[:,:3]) and exact(rfeature,altered_feature),
                             'generated_current_or_future_label_changed_parent_prefix')
                    causal_pairs+=1
                def run_step():
                    return train_step(m,opt,b,c.adaptive,arm,c.lock['instrument'],audit_prior=i<2)
                step,wall,event=c.prior.clocks('cuda',run_step)
                if i<2:
                    need(exact(rpred,step.predicted) and exact(rfeature,step.feature),
                         'observed_E356_forward_differs_from_E340')
                    if arm==ARMS[0]:
                        src=source.train_step(base,c.reader.predictor,reference,b,c.adaptive,
                                              'native_teacher',c.lock,counters)
                        need(exact(step.loss,src.loss),'unmodified_objective_differs_from_native')
                        previous.exact_opt(m,opt,base,reference,c.prior)
                if i>=warm:
                    trace.append(step.reason)

                    rel.append(abs(step.actual_norm-step.reference_norm))
                    strengths.append(step.strength)
                    separations.append(step.parameter_separation_ratio)
                    if step.reference_norm>c.lock['instrument']['min_norm']:
                        cross_ratios.append(step.cross_pullback_norm/step.reference_norm)
                    times.append((wall,event))
                parent.time_guard(c,start,'cuda')
            engaged=trace.count(ACTIVE)/count
            minimum=.2
            allowance=c.lock['admission']
            elapsed=sum(a for a,b in times)

            forecast=(allowance['projection_multiplier']*elapsed*c.lock['fit_updates']/count)+allowance['closeout_seconds']
            passed=(causal_pairs==2 and len(times)==count and engaged>=minimum
                    and 0 < forecast <= allowance['max_projection_s']
                    and max(c.prior.memory('cuda').values())<=allowance['cuda_reserved_bytes_max']
                    and 'actual_norm_mismatch' not in trace)
            need(len(cross_ratios)>0,'cannot_measure_cross_parameter_norm_relative_to_native')
            def describe(xs):
                return {'min':min(xs),'median':median(xs),'max':max(xs)}

            lanes[arch+'/'+arm]={'active_fraction':engaged,'passes':passed,
                                 'strength':describe(strengths),'cross_norm_over_native':describe(cross_ratios),
                                 'normalized_direction_separation':describe(separations),'updates':count,'reasons':dict(Counter(trace)),
                                 'matched_forward_and_prior_checks':2,'native_exact_adamw_steps':2 if arm==ARMS[0] else 0,
                                 'wall_s':elapsed,'device_s':sum(b for a,b in times),'projected_fit_s':forecast,
                                 'max_applied_aux_norm_error':max(rel)}
    passed=all(lane['passes'] for lane in lanes.values())
    receipt=parent.write(args.output,{'study':STUDY,'protocol_sha256':PROTOCOL,'generated_scope_only':True,
            'E340_prepared_input_sha256':args.prepare_pin,'E349_stage_sha256':E349_STAGE,'runtime':runtime,
            'same_forward_scope_and_native_exact_gradient_fit_controls':True,'all_six_lanes_passed':passed,
            'new_generated_tape':tape.receipt,'initialization_seed':init_seed,'source_domain':'kam-e360-generated-only-v1',
            'E356_stopped_diagnostic_sha256':'adf370f8fe17942c21e8a1364fef00d7f3b054a768ba959db99dcf0418a5dc89',
            'lanes':lanes,'application_wall_s':perf_counter()-start,'peak':c.prior.memory('cuda'),
            'parent_checkpoint_or_held_access':False})


    return (receipt,passed)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    for field in ('e349-stage','e340-stage','e337-stage','e337-safe','canary','prepared','output'):
        cli.add_argument('--'+field,type=Path,required=True)
    args=cli.parse_args()
    start=perf_counter()
    receipt,passed=try_canary(args,*context(args),start)
    print(receipt)
    raise SystemExit(0 if passed else 2)
