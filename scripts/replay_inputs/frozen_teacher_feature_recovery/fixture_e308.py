"""Independent exhaustive role and generated probe/online-solver checks."""
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import run_e290 as e290
from adaptive_readout import COEFFICIENT_PRIOR
from diagnose_e303 import donor_indices,predict
from evaluate_e308 import LEARNED,TEACHER_PRIOR,VARIANTS,assessment,capture,choices,exact
from probe_e308 import fit_probe, summarize, training_schedule
from run_e308 import readonly_snapshot,reconstruct,train_probes
from source_e303 import PreviousRoles
from source_e308 import LOCK, Role, domain_geometry, generated_role, teacher_vectors, verify_stage


def check_structure(cfg):
    tables,roles=domain_geometry(cfg)
    cumulative={}; original={}; finite={}
    for name,rows in tables.items():
        current=set(map(tuple,rows.tolist())); bare=set(); spans=set()
        for raw in current:
            v=tuple(x-4 for x in raw)
            factor=next((k for k in (4,3,2) if all(x%k==0 for x in v)),1) if any(v) else 1
            primitive=tuple(x//factor for x in v)
            expected=int.from_bytes(sha256(('kam-e308-direction-v1/'+','.join(map(str,primitive))).encode()).digest()[:8], 'big')%100
            answer='fit' if expected<60 else 'calibration' if expected<80 else 'assessment'
            assert answer==name
            spans.add(primitive)
            integer_witness=[]
            for cues in product((0,1),repeat=4):
                sign1=(1-2*cues[0])*(1-2*cues[1]); sign2=(1-2*cues[2])*(1-2*cues[3])
                integer_witness.append([sign1*v[0],sign1*v[1],sign2*v[2],sign2*v[3]])
                bare.add((*cues,*(value+2 for value in raw),11))
            assert tuple(map(sum,zip(*integer_witness,strict=True)))==(0,0,0,0)
        assert len(bare)==16*len(current) and len(spans)==roles[name]['primitive_signed_directions']
        assert not cumulative.keys() & current and not original.keys()&spans and not finite.keys()&bare
        cumulative.update({key:name for key in current}); original.update({key:name for key in spans});finite.update({key:name for key in bare})
    assert len(cumulative)==6561 and len(finite)==104976 and len(original)==5857
    assert roles['fit']['role_admits_zero_scalar'] is True
    return tables,{'all_scalar_tuples_checked':len(cumulative),'all_visible_wires_checked':len(finite),
                   'primitive_signed_directions':len(original),'every_raw_cue_expectation_exact_zero':True,'role_limits':roles}


def reject(action,text):
    try:
        action()
    except ValueError as error:
        assert text in str(error)
    else:
        raise AssertionError('fixture expected a fail-closed error')


def engine_fixture(cfg,p,tables):
    d=deepcopy(cfg)
    for i,role in enumerate(d['roles'].values()):
        role.update({'domain':f'fixture-{i}','episodes':12,'seed':3018+i})
    d['silu'].update({'batch':32,'updates':6,'ages':[2,4,6]})
    seen=PreviousRoles()
    reject(lambda:generated_role(d,tables,'assessment',seen),'authority')
    fit=generated_role(d,tables,'fit',seen); cal=generated_role(d,tables,'calibration',seen)
    assert seen.audit['E308-calibration']['complete_row_overlap_with_prior_roles']==0
    assert seen.audit['E308-calibration']['bare_input_rows_repeated_from_prior_roles']==0
    schedule,commit=training_schedule(d,fit.y.numel())
    assert schedule.shape==(6,32) and len(schedule.unique())==6*32
    assert training_schedule(d,fit.y.numel())[1]==commit
    checks={}
    for tag,(adaptive,_) in LEARNED.items():
        m=e290.model(p,p['paired_seeds'][0],adaptive,'cpu').eval().requires_grad_(False)
        before=e290.weight_pin(m)
        fa,passes=capture(m,fit,12,'cpu'); ca,_=capture(m,cal,12,'cpu')
        assert all(passes[k] == v for k,v in {'native_encoder_input_shape':[288,9],
                     'pre_head_hook_operand_shape':[288,9,32],'physical_encoder_batches':1,'checked_rows':288}.items())
        assert exact(fa['post4'],e290.features(m,fit.x))
        for width in ('pre32','post4'):
            learned,row=fit_probe(d,fa[width],fit.teacher,fit.nonzero,ca[width],cal.teacher,cal.nonzero,
                                    p['paired_seeds'][0],schedule,'cpu')
            val=learned.predict(ca[width],cal.nonzero,'selected')
            assert val.shape==cal.teacher.shape and summarize(val,cal.teacher)==row['calibration']['selected']
            assert learned.state_pin()==row['probe_selected_tensor_sha256'] and row['silu_optimizer_steps']==6
            checks[tag,width]=row['silu_initial_sha256']
        assert before==e290.weight_pin(m)
    assert all(checks['K4',w]==checks['T1',w] for w in ('pre32','post4'))
    with TemporaryDirectory() as tmp:
        output=Path(tmp)/'simulated-fixture-calibration.json'
        digest='5'*64
        register={basis:{'affine':'0.25','silu':'inf','selected':'0.25'} for basis in ('K4/pre32','K4/post4','T1/pre32','T1/post4','raw/raw4')}
        register.update({'teacher/oracle4':{'oracle':'0.25'},'zero/zero4':{'zero':'inf'}})
        committed={'study':d['study'],'lock_sha256':LOCK,'assessment_constructed':False,'fit_tape':fit.pin,'calibration_tape':cal.pin,
                   'probe_optimizers_completed':21, 'source_direction_roles':domain_geometry(d)[1],
                   'endpoint_replay_sha256':digest,'probe_common_order_sha256':digest,'probe_optimizer':d['silu'],
                   'checkpoint_tensors_sha256':{str(i):digest for i in range(20)},
                   'probe_picks':{str(i):{'probe_selected_tensor_sha256':digest,'selected_family':'affine','silu_optimizer_steps':6,
                                          'selected_affine_penalty':0.01,'selected_silu_age':2} for i in range(21)},
                   'prefix_regularizer_picks':register}
        pin=e290.seal(output,committed)
        reject(lambda:generated_role(d,tables,'assessment',seen,release=(output,'wrong'),expected=committed),'authority')
        assessment_source=generated_role(d,tables,'assessment',seen,release=(output,pin),expected=committed)
        assert seen.audit['E308-assessment']['complete_row_overlap_with_prior_roles']==0
        assert not seen.audit['E308-assessment']['bare_input_rows_repeated_from_prior_roles']
        assert assessment_source.x.shape==(12,24,9)
    return {'closed_fits_anchor_picks':len(checks),'original_encoder_bytes_unchanged':True,
            'only_fixture_role_domains_constructed':True,'fixture_minibatch_schedule_deterministic':True}



def orchestration_fixture(cfg,p,tables):
    d=deepcopy(cfg)
    for i,role in enumerate(d['roles'].values()):
        role.update({'domain':f'workflow-fixture-{i}','episodes':12,'seed':308210+i})
    d['silu'].update({'batch':32,'updates':2,'ages':[1,2]})
    d['bootstrap']['draws']=32
    seen=PreviousRoles()
    fit=generated_role(d,tables,'fit',seen)
    cal=generated_role(d,tables,'calibration',seen)
    models={(seed,arm):e290.model(p,seed,arm,'cpu').eval().requires_grad_(False) for seed,arm in e290.cases(p)}
    before=readonly_snapshot(models)
    probes,decoded,records,clock,stats=train_probes(d,p,models,fit,cal,lambda:None,device='cpu')
    lambdas,_=choices(d,p,cal,decoded)
    assert len(probes)==len(records)==21 and len(stats)==10
    prepared={'study':d['study'],'lock_sha256':LOCK,'assessment_constructed':False,'fit_tape':fit.pin,'calibration_tape':cal.pin,
              'probe_optimizers_completed':21,'source_direction_roles':domain_geometry(d)[1],
              'endpoint_replay_sha256':sha256(b'fixture-endpoint').hexdigest(),'probe_common_order_sha256':clock,
              'probe_optimizer':d['silu'],'checkpoint_tensors_sha256':before,'probe_picks':records,'prefix_regularizer_picks':lambdas}
    with TemporaryDirectory() as tmp:
        target=Path(tmp)/'workflow-fixture-calibration.json'
        committed=e290.seal(target,prepared)
        a=generated_role(d,tables,'assessment',seen,release=(target,committed),expected=prepared)
        decoded,original,measure=reconstruct(p,d,models,a,probes,lambda:None,device='cpu')
    post=assessment(d,p,a,decoded,lambdas,original)
    assert readonly_snapshot(models)==before and len(measure)==10 and len(post['fixed_preexisting_checkpoint_outcomes'])==6
    assert len(post['selected_recovery_decisions'])==4 and len(post['probe_prefix_and_control_metrics'])==7
    return {'checkpoint_shells':len(models),'successful_tiny_probe_workflows':len(probes),'fit_before_frozen_calibration_and_fixture_assessment':True,
            'original_final_fit_weights_used':False}


def prefix_fixture(cfg,p):
    n=12
    h=torch.eye(4,dtype=torch.float64).repeat(6,1)[None].repeat(n,1,1)
    mu=TEACHER_PRIOR
    coeff=mu+torch.arange(1,n+1,dtype=torch.float64)[:,None]/4
    yy=(h*coeff[:,None]).sum(-1)
    model=predict(h,yy,mu,'0.25')
    manual=torch.zeros_like(model)
    for k in range(24):
        segment=h[:,:k]; response=yy[:,:k,None]
        m=segment.transpose(-1,-2)@segment+torch.eye(4,dtype=torch.float64)*.25
        c=segment.transpose(-1,-2)@response+.25*mu[None,:,None]
        manual[:,k]=(h[:,k]*torch.linalg.solve(m,c).squeeze(-1)).sum(-1)
    assert torch.allclose(model,manual,atol=1e-12,rtol=0)
    for pivot in [0,4,12,23]:
        perturbed=yy.clone();perturbed[:,pivot:]+=500
        pred=predict(h,perturbed,mu,'0.25')
        assert exact(model[:,:pivot+1],pred[:,:pivot+1])
    raw=torch.zeros_like(h); v=torch.ones((n,24,1),dtype=torch.bool)
    x=torch.zeros((n,24,9),dtype=torch.long)
    scope=Role('only-fixture',x,yy.float(),h.float(),raw.float(),v,{})
    oracle=predict(h,yy,mu,'0.25'); wrong=predict(h,yy[donor_indices(n)],mu,'0.25')
    assert (oracle[:,12:]-yy[:,12:]).square().mean() < (wrong[:,12:]-yy[:,12:]).square().mean()
    demo={}; lambdas={}
    for bank in ('K4','T1'):
        for width in ('pre32','post4'):
            key=f'{bank}/{width}'
            val,selected_lam=(h,'0.25') if width=='pre32' else (raw,'inf')
            demo[key]={u:[val]*5 for u in VARIANTS};lambdas[key]={u:selected_lam for u in VARIANTS}
    small=deepcopy(cfg);small['bootstrap']['draws']=128
    outcome=assessment(small,p,scope,demo,lambdas,{})
    verdict=outcome['selected_recovery_decisions']
    assert all(verdict[f'{bank}/pre32']['strong_recovery_passed'] for bank in ('K4','T1'))
    assert not any(verdict[f'{bank}/post4']['strong_recovery_passed'] for bank in ('K4','T1'))
    oracle_delta=outcome['selected_mechanistic_prehead_minus_posthead']['T1']['teacher_r2_pre32_minus_post4']
    assert np.allclose(oracle_delta['central_95'],[1.,1.],rtol=0,atol=1e-12)
    return {'standalone_causal_prefix_affine_system_cases':24*n,'future_and_current_label_checks':4,
            'teacher_and_donor_matched_checks_passed':True,'recovery_gate_controls_passed':True}


def main():
    cfg,_,p,*_=verify_stage()
    e290.runtime(p,'cpu')
    tables,structure=check_structure(cfg)
    receipt={'structure':structure,'native_hooks_and_probes':engine_fixture(cfg,p,tables),'prefix':prefix_fixture(cfg,p),
           'generated_orchestration':orchestration_fixture(cfg,p,tables),
           'checkpoint_tensors_and_original_held_used':False,'e308_production_roles_constructed':False}
    print(json.dumps(receipt,sort_keys=True,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
