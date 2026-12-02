"""Generated qualification and matched training for the E363 auxiliary derivative test."""
from argparse import ArgumentParser
from collections import Counter
from importlib import import_module
from math import isfinite
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from step_e363 import ACTIVE, ARMS, exact, need, prepare, train_step


HERE=Path(__file__).resolve().parent
STUDY='kam-e363-bounded-cross-normalization-development-v1'
PROTOCOL='eb998d9642dd4f5bea730d926a13e43449a2cd35f4f82b25815f5b64e935e2f8'
E349_STAGE='65eccf90dddb006e49d12b505199b92db31432ae02f3550ac3980059bc610338'
E340_DEVELOPMENT='cd62eff5032258f22f7f11254e3e640fa56ddcfe2d2ee5d8c5a25b231f05e44e'
GENERATED_ARMS=('native_teacher','blocked_cross_gradient','amplified_cross_gradient')
GENERATED_PIN='2ad230cf2eb4be21fd3f94224d75ddde8e295262757954515cf325596e4a01a8'


def context(args):
    import hashlib

    def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
    need(sha(HERE/'PROSPECTIVE_E363.md')==PROTOCOL,'frozen_E363_protocol_changed')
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


def role_cells(c):
    return tuple((seed,arch,arm) for seed in c.lock['seeds'] for arch in c.lock['architectures'] for arm in ARMS)


def train(args,previous,parent,source,balance,c,prepared,runtime,start):
    parent_receipt=parent.read(args.e340_development,E340_DEVELOPMENT)
    need(args.e363_canary_sha256==GENERATED_PIN,'exact_generated_E360_receipt_pin_changed')
    stage=parent.read(args.e363_canary,GENERATED_PIN)
    need(stage['study']=='kam-e360-bounded-cross-normalization-v1' and stage['protocol_sha256']=='4bbf77e3d34f1aa4025e4fd4556b697f3a829fca41ab42b4c603b32496b1ba01' and stage['runtime']==runtime and
         stage['generated_scope_only'] is stage['all_six_lanes_passed'] is True and
         stage['parent_checkpoint_or_held_access'] is False and
         set(stage['lanes'])=={arch+'/'+arm for arch in c.lock['architectures'] for arm in GENERATED_ARMS},
         'verified_generated_E363_canary_required')
    need(parent_receipt['all_30_matched_fit_terminals_authenticated'] is True and
         parent_receipt['all_parent_held_roles_remain_closed'] is True and 0<=args.cell<30,
         'verified_generated_E340_parent_required')
    selected=role_cells(c)[args.cell]
    seed,arch,arm=selected
    fit=parent.tape(c,'fit',seed)
    dev=parent.tape(c,'causal_development',c.lock['causal_development_seed'])
    need(fit.receipt==prepared['roles']['fit'][str(seed)] and
         dev.receipt==prepared['roles']['causal_development'],'experiment_changed_registered_data_roles')
    series=parent_receipt['matched_fit_telemetry_aggregate'][f'{seed}/{arch}/native_teacher']
    m=c.prior.model(c.model_plan,seed,arch,'cuda').train()
    opt=c.prior.optimize(c.model_plan,m,'cuda')
    x,y,t=(v.to('cuda') for v in fit.fields()[:3])
    size=c.lock['batch_episodes']
    native_match={}
    stage_table={}
    notices=Counter()
    cross_norms=[]
    separation=[]
    worst_norm_relative=0.
    opt_times=[]
    last=0
    late=None
    torch.cuda.reset_peak_memory_stats()

    for age in c.lock['ages']:
        m.train()
        reason_counts=Counter()
        def segment():
            nonlocal worst_norm_relative
            for i in range(last,age):
                if i%64==0:
                    parent.time_guard(c,start,'cuda')
                b=tuple(v[i*size:(i+1)*size] for v in (x,y,t))
                update=train_step(m,opt,b,c.adaptive,arm,c.lock['instrument'],audit_prior=False)
                reason_counts[update.reason]+=1
                cross_norms.append(update.cross_output_gradient_norm)
                separation.append(update.parameter_separation_ratio)
                if update.reference_norm>1e-12:
                    relative=abs(update.actual_norm-update.reference_norm)/update.reference_norm
                    worst_norm_relative=max(worst_norm_relative,relative)
        if age:
            _,wall,event=c.prior.clocks('cuda',segment)
            parent.optimizer_age(m,opt,age)
            opt_times.append({'first_update':last,'last_exclusive':age,'wall_s':wall,'event_s':event})
        identity=c.prior.weight_pin(m)
        if arm==ARMS[0] or age==0:
            need(identity==series['ages'][str(age)]['new_checkpoint']['tensor_sha256'],
                 'native_or_initial_parameter_fingerprint_mismatched_E340')
            native_match[str(age)]=True
        (causal,late),c_wall,c_event=c.prior.clocks('cuda',lambda:parent.causal_readout(c,m,dev,'cuda'))
        if arm==ARMS[0]:
            need(causal==series['ages'][str(age)]['causal_development'],
                 'unmodified_model_causal_development_score_changed')
        stage_table[str(age)]={'weight_tensor_sha256':identity,'causal_development':causal,
                               'causal_wall_s':c_wall,'causal_event_s':c_event,'segment_counters':dict(reason_counts)}
        notices.update(reason_counts)
        last=age
    carriers=parent.probe_prematerialize(c)
    (probes,errs,denom),probe_wall,probe_event=c.prior.clocks('cuda',lambda:parent.full_probes(c,m,carriers,'cuda'))
    if arm==ARMS[0]:
        need(probes==series['new_E337_affine_probe'],'unmodified_model_native_probe_changed')
    need(len(notices)>0 and sum(notices.values())==c.lock['fit_updates'] and
         len(cross_norms)==len(separation)==sum(notices.values()) and all(isfinite(x) for x in cross_norms+separation) and
         c.source.typed_pin(denom,'<f8')==prepared['ordered_assessment_teacher_null_sha256'],
         'E363_gradient_or_development_denominator_changed')
    parent.time_guard(c,start,'cuda')
    folder=args.output/f'cell-{args.cell:02d}'
    folder.mkdir(mode=0o700)
    private=parent.write(folder/'development.private.json', {'study':STUDY,'cell':args.cell,
            'normalized_affine_sse_by_ordered_group_and_block':errs.tolist(),
            'teacher_null_sse_by_ordered_group_and_block':denom.tolist(),
            'native_late_nmse_by_ordered_episode':late})
    return parent.write(folder/'terminal.safe.json',{'study':STUDY,'protocol_sha256':PROTOCOL,
            'cell':args.cell,'seed':seed,'architecture':arch,'arm':arm,'status':'complete','runtime':runtime,
            'E340_preparation_sha256':args.prepare_pin,'E340_development_sha256':E340_DEVELOPMENT,
            'E360_generated_receipt_sha256':args.e363_canary_sha256,'private_score_sha256':private,
            'fit_updates':c.lock['fit_updates'],'parameters':sum(z.numel() for z in m.parameters()),
            'active_update_fraction':notices[ACTIVE]/c.lock['fit_updates'],'arm_update_decisions':dict(notices),
            'mean_off_diagonal_output_grad_norm':float(np.mean(cross_norms)),
            'mean_parameter_separation_ratio':float(np.mean(separation)),
            'max_applied_auxiliary_norm_relative_error':worst_norm_relative,'ages':stage_table,
            'native_control_exact_ages':native_match,'distinct_prefix_causal_probe':probes,
            'fit_timing':opt_times,'probe_wall_s':probe_wall,'probe_cuda_s':probe_event,
            'allocator_peak':c.prior.memory('cuda'),'application_wall_s':perf_counter()-start,
            'earlier_checkpoint_weights_or_held_opened':False})



if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    for field in ('e349-stage','e340-stage','e337-stage','e337-safe','canary','prepared',
                  'output','e340-development','e363-canary'):
        cli.add_argument('--'+field,type=Path,required=True)
    cli.add_argument('--e363-canary-sha256',required=True)
    cli.add_argument('--cell',type=int,required=True)
    args=cli.parse_args()
    start=perf_counter()
    print(train(args,*context(args),start))
