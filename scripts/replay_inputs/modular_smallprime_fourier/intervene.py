"""Gate the fresh fits, seal fit-only Fourier directions, and open final cases once."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fit_study import (ROOT, PLAN_PIN, array_hash, configured_runtime, file_hash, group_values,
                        materialize, model_pair, read, read_plan, split_groups, verify_manifest, write_json)

CONTROL_COUNT = 8
PERMUTATION_OFFSET = 1780011
RANDOM_BASIS_OFFSET = 7026097
RESAMPLE_SEED = 8707211
RESAMPLE_DRAWS = 4000


def completed_fits(plan):
    manifest,manifest_pin=verify_manifest(plan)
    rows={}
    files={}
    expected={f'fit-{s}-{arm}.json' for s,arm in product(plan['fit_seeds'],plan['ordered_arms'])}
    assert {p.name for p in ROOT.glob('fit-*.json')}==expected
    for seed,arm in product(plan['fit_seeds'],plan['ordered_arms']):
        path=ROOT/f'fit-{seed}-{arm}.json'
        row=read(path)
        assert (row['seed'],row['arm'],row['manifest_sha256'])==(seed,arm,manifest_pin)
        assert row['checkpoint_sha256']==file_hash(ROOT/f'checkpoint-{seed}-{arm}.pt')
        assert row['shared_training_order_sha256']==manifest['phases_by_fit_seed'][str(seed)]['shared_training_order_sha256']
        assert row['parameters']==manifest['model_parameter_counts'][arm]
        assert row['matched_optimizer_updates']==plan['total_steps']
        assert row['matched_training_labels']==plan['total_steps']*plan['batch_size']
        assert not row['final_features_or_labels_materialized']
        assert {int(age) for age in row['ages']}==set(plan['learning_checkpoints'])
        assert all(age['training']['groups']==347 and age['development']['groups']==74 for age in row['ages'].values())
        rows[seed,arm]=row
        files[path.name]=file_hash(path)
    return rows,manifest,manifest_pin,files


def meets_acquisition(row):
    age=row['ages']
    return (min(age[k]['development']['strict_group_accuracy'] for k in ('4096','6144'))>=.90
            and age['6144']['training']['strict_group_accuracy']>=.99)


def gate(plan):
    rows,manifest,manifest_pin,files=completed_fits(plan)
    eligible={s: all(meets_acquisition(rows[s,arm]) for arm in plan['ordered_arms']) for s in plan['fit_seeds']}
    stage={
        'protocol':plan['protocol'],'plan_sha256':PLAN_PIN,'intervention_runner_sha256':file_hash(Path(__file__)),
        'fit_manifest_sha256':manifest_pin,'fit_receipt_sha256':files,
        'parameter_counts':manifest['model_parameter_counts'],
        'passed_acquisition_gate':sum(eligible.values())>=2,'qualified_paired_seeds':[s for s,ok in eligible.items() if ok],
        'curve_summary_by_seed_and_arm': {str(s):{arm:{'fit_and_development_ages':rows[s,arm]['ages'],
                         'qualified':meets_acquisition(rows[s,arm]),
                         'seconds':rows[s,arm]['cpu_seconds_training_and_metric_checks']}
                        for arm in plan['ordered_arms']} for s in plan['fit_seeds']},
        'complete_verified_fits':len(rows),'final_features_or_labels_materialized':False,
        'controlled_fit_receipts_only':True,
    }
    write_json(ROOT/'acquisition-decision.json',stage)
    if not stage['passed_acquisition_gate']:
        write_json(ROOT/'aggregate-receipt.json',{
            'protocol':plan['protocol'],'plan_sha256':PLAN_PIN,'fit_acquisition_gate_passed':False,
            'geometry_or_intervention_outcomes_opened':False,'final_features_or_labels_materialized':False,
            'reason':'Fewer than two matched seeds cleared both fixed development ages and final training criterion.',
            'acquisition_decision_sha256':file_hash(ROOT/'acquisition-decision.json'),
            'complete_verified_fits':len(rows),'qualified_paired_seed_count':sum(eligible.values()),
            'exposed_work_package':'CPU feasibility on generated p=31 only',
        })
    print(f'Locked p=31 development acquisition gate {"passed" if stage["passed_acquisition_gate"] else "missed"}. Matched qualified seeds {sum(eligible.values())}/3.')


def load_gate(plan):
    decision=read(ROOT/'acquisition-decision.json')
    rows,manifest,manifest_pin,files=completed_fits(plan)
    assert decision['fit_manifest_sha256']==manifest_pin and decision['fit_receipt_sha256']==files
    assert decision['intervention_runner_sha256']==file_hash(Path(__file__)) and decision['plan_sha256']==PLAN_PIN
    assert decision['passed_acquisition_gate'] and not decision['final_features_or_labels_materialized']
    return decision,manifest,rows


def fitted_models(plan,reference,seed,manifest_pin):
    models,_=model_pair(reference,plan,seed,plan['prime'])
    for arm,model in models.items():
        receipt=read(ROOT/f'fit-{seed}-{arm}.json')
        file=ROOT/f'checkpoint-{seed}-{arm}.pt'
        assert file_hash(file)==receipt['checkpoint_sha256']
        state=torch.load(file,weights_only=True,map_location='cpu')
        assert (state['seed'],state['arm'],state['manifest_sha256'])==(seed,arm,manifest_pin)
        model.load_state_dict(state['weights'],strict=True)
        model.eval()
    return models


@torch.no_grad()
def features(model,x):
    taps=[]
    def capture(layer,args):
        assert len(args)==1
        taps.append(args[0].detach())
    hook=model.readout.register_forward_pre_hook(capture)
    try:
        direct=model(x)
    finally:
        hook.remove()
    assert len(taps)==1
    hidden=taps[0]
    torch.testing.assert_close(model.readout(hidden),direct,atol=0,rtol=0)
    return hidden.double(),direct


def phase_controls(seed,p):
    generator=np.random.Generator(np.random.PCG64(seed+PERMUTATION_OFFSET))
    options=[]
    values=np.arange(p)
    while len(options)<CONTROL_COUNT:
        row=generator.permutation(p)
        if np.array_equal(row,(row[0]+(row[1]-row[0])*values)%p):
            continue
        if any(np.array_equal(row,x) for x in options):
            continue
        options.append(row)
    return torch.tensor(np.stack(options),dtype=torch.int64)


def fourier_basis(hidden, labels, prime):
    c=hidden-hidden.mean(0)
    choices=[]
    for mode in range(1,(prime+1)//2):
        angle=labels.double()*(2*torch.pi*mode/prime)
        phase=torch.stack((angle.cos(),angle.sin()),dim=1)
        phase-=phase.mean(0)
        eigen,rotation=torch.linalg.eigh((phase.T@phase)/len(phase))
        assert eigen.min()>1e-8
        whiten=phase@(rotation*eigen.rsqrt())@rotation.T
        covariance=c.T@whiten/len(c)
        alignment=float(covariance.square().sum())
        choices.append((alignment,mode,covariance))
    picked=sorted(choices,key=lambda row:(-row[0],row[1]))[:3]
    columns=torch.cat([row[2] for row in picked],dim=1)
    assert torch.linalg.svdvals(columns).min()>1e-8
    q,_=torch.linalg.qr(columns,mode='reduced')
    verify_basis(q)
    return q,[row[1] for row in picked]


def verify_basis(u):
    assert u.ndim==2 and u.shape==(32,6) and u.dtype==torch.float64
    torch.testing.assert_close(u.T@u,torch.eye(6,dtype=torch.float64),rtol=0,atol=5e-13)


def prepare(plan,reference):
    gate_data,manifest,rows=load_gate(plan)
    seal={}
    for seed in gate_data['qualified_paired_seeds']:
        fit_groups,_,_=split_groups(plan,seed)
        assert array_hash(fit_groups)==manifest['phases_by_fit_seed'][str(seed)]['groups_fit']
        train=materialize(plan['prime'],fit_groups)
        phase=phase_controls(seed,plan['prime'])
        random=torch.Generator().manual_seed(seed+RANDOM_BASIS_OFFSET)
        rb=[torch.linalg.qr(torch.randn((32,6),generator=random,dtype=torch.float64),mode='reduced')[0]
            for _ in range(CONTROL_COUNT)]
        for u in rb:
            verify_basis(u)
        models=fitted_models(plan,reference,seed,gate_data['fit_manifest_sha256'])
        for arm,model in models.items():
            hidden,_=features(model,train[0])
            basis,modes=fourier_basis(hidden,train[1],plan['prime'])
            rotated=[fourier_basis(hidden,row[train[1]],plan['prime']) for row in phase]
            name=f'fit-only-directions-{seed}-{arm}.pt'
            seal[f'{seed}-{arm}']={
                'direction_file':name,'checkpoint_sha256':rows[seed,arm]['checkpoint_sha256'],
                'primary_fit_only_frequency_numbers':modes,
                'phase_permutation_sha256':array_hash(phase.numpy()),
                'phase_permuted_fit_only_frequency_numbers':[item[1] for item in rotated],
            }
            with (ROOT/name).open('xb') as output:
                torch.save({'fit_hidden_mean':hidden.mean(0),'primary':basis,
                            'phase':torch.stack([item[0] for item in rotated]),'random':torch.stack(rb)},output)
            seal[f'{seed}-{arm}']['direction_file_sha256']=file_hash(ROOT/name)
    write_json(ROOT/'direction-seal.json',{'protocol':plan['protocol'],'plan_sha256':PLAN_PIN,
        'intervention_runner_sha256':file_hash(Path(__file__)),
        'acquisition_decision_sha256':file_hash(ROOT/'acquisition-decision.json'),
        'fit_only_directions':seal,'control_replicate_count':CONTROL_COUNT,
        'phase_permutation_seed_offset':PERMUTATION_OFFSET,'random_basis_seed_offset':RANDOM_BASIS_OFFSET,
        'bootstrap_seed':RESAMPLE_SEED,'bootstrap_replicates':RESAMPLE_DRAWS,
        'final_features_or_labels_materialized':False})
    print(f'Locked fit-only perturbation directions for {len(seal)} models. Final cases remain closed.')


def removal(centered,basis):
    return -((centered@basis)@basis.T)


def match_displacement(candidate,basis,norm):
    measured=torch.linalg.vector_norm(candidate,dim=1)
    active=measured>1e-14
    direction=torch.where(active[:,None],candidate/measured.clamp_min(1e-14)[:,None],-basis[:,0].expand_as(candidate))
    output=direction*norm[:,None]
    actual=torch.linalg.vector_norm(output,dim=1)
    torch.testing.assert_close(actual,norm,rtol=1e-12,atol=1e-12)
    return output,int((~active & (norm>0)).sum()),float((actual-norm).abs().max())


@torch.no_grad()
def mechanism(model,data,stored):
    x,y,g=data
    hidden,native_original=features(model,x)
    layer=model.readout.weight.detach().double()
    native=F.linear(hidden,layer)
    assert torch.equal(native.argmax(-1),native_original.argmax(-1))
    centered=hidden-stored['fit_hidden_mean']
    base=removal(centered,stored['primary'])
    norm=torch.linalg.vector_norm(base,dim=1)
    limits={'max_matched_norm_error':0.,'fallback_to_first_basis_vector':0}
    rows={'native':[native],'fourier':[F.linear(hidden+base,layer)]}
    for key in ('phase','random'):
        rows[key]=[]
        for u in stored[key]:
            verify_basis(u)
            delta,fallback,err=match_displacement(removal(centered,u),u,norm)
            limits['max_matched_norm_error']=max(limits['max_matched_norm_error'],err)
            limits['fallback_to_first_basis_vector']+=fallback
            rows[key].append(F.linear(hidden+delta,layer))
    losses={}
    endpoints={}
    for name,logits in rows.items():
        scored=[group_values(q,y,g) for q in logits]
        losses[name]=torch.stack([z[0] for z in scored]).mean(0).numpy()
        accuracy=torch.stack([z[1].double() for z in scored]).mean()
        endpoints[name]={'mean_group_nll':float(losses[name].mean()),'strict_group_accuracy':float(accuracy)}
    return {'endpoints':endpoints,'displacement_check':limits},losses


def crossed_ci(same_ordered_group_gaps):
    dat=np.stack(same_ordered_group_gaps)
    assert dat.ndim==2 and dat.shape[1]==75
    seeds,groups=dat.shape
    generator=np.random.Generator(np.random.PCG64(RESAMPLE_SEED))
    draws=generator.integers(seeds,size=(RESAMPLE_DRAWS,seeds))
    group=generator.integers(groups,size=(RESAMPLE_DRAWS,seeds,groups))
    aggregated=dat[draws[:,:,None],group].mean((1,2))
    return [float(q) for q in np.quantile(aggregated,(.025,.975))]


def open_final(plan,reference):
    gate_data,manifest,rows=load_gate(plan)
    seal=read(ROOT/'direction-seal.json')
    assert seal['intervention_runner_sha256']==file_hash(Path(__file__)) and seal['plan_sha256']==PLAN_PIN
    assert seal['acquisition_decision_sha256']==file_hash(ROOT/'acquisition-decision.json')
    assert not seal['final_features_or_labels_materialized']
    eligible=gate_data['qualified_paired_seeds']
    locks=seal['fit_only_directions']
    assert set(locks)=={f'{s}-{arm}' for s,arm in product(eligible,plan['ordered_arms'])}
    for s,arm in product(eligible,plan['ordered_arms']):
        row=locks[f'{s}-{arm}']
        assert row['direction_file_sha256']==file_hash(ROOT/row['direction_file'])
        assert rows[s,arm]['checkpoint_sha256']==row['checkpoint_sha256']
    write_json(ROOT/'final-open-marker.json',{'plan_sha256':PLAN_PIN,
        'sealed_fit_only_directions_sha256':file_hash(ROOT/'direction-seal.json'),
        'eligible_seed_count':len(eligible)})
    report={}
    pairs=defaultdict(list)
    native_ok=True
    positive=defaultdict(int)
    all_contrasts=[]
    for s in eligible:
        _,_,final=split_groups(plan,s)
        assert array_hash(final)==manifest['phases_by_fit_seed'][str(s)]['groups_final']
        data=materialize(plan['prime'],final)
        reports={}
        this_seed=[]
        for arm,model in fitted_models(plan,reference,s,gate_data['fit_manifest_sha256']).items():
            receipt=locks[f'{s}-{arm}']
            vectors=torch.load(ROOT/receipt['direction_file'],weights_only=True,map_location='cpu')
            summary,values=mechanism(model,data,vectors)
            native_ok &= summary['endpoints']['native']['strict_group_accuracy']>=.85
            reports[arm]=summary
            arm_direction=[]
            for comparator in ('random','phase'):
                gap=values['fourier']-values[comparator]
                pairs[arm,comparator].append(gap)
                arm_direction.append(float(gap.mean())>0)
            positive[arm]+=all(arm_direction)
            this_seed.extend(arm_direction)
        assert len(this_seed)==4
        all_contrasts.append(all(this_seed))
        report[str(s)]=reports
    effects={f'{arm}_fourier_minus_{control}':{
        'mean_effect_nats':float(np.stack(delta).mean()),'crossed_fit_seed_group_95pct_interval_nats':crossed_ci(delta),
        'paired_seed_effect_nats':[float(d.mean()) for d in delta]}
        for (arm,control),delta in pairs.items()}
    passed=native_ok and all(item['mean_effect_nats']>=.02 for item in effects.values()) and sum(all_contrasts)>=2
    out={'protocol':plan['protocol'],'plan_sha256':PLAN_PIN,'fit_acquisition_gate_passed':True,
         'original_exposure_fixture': 'Generated p=31 CPU only',
         'acquisition_decision_sha256':file_hash(ROOT/'acquisition-decision.json'),
         'fit_only_interventions_sha256':file_hash(ROOT/'direction-seal.json'),
         'final_open_marker_sha256':file_hash(ROOT/'final-open-marker.json'),
         'qualified_paired_seeds':eligible,'final_features_or_labels_materialized':True,
         'plain_heldout_accuracy_gate_passed':bool(native_ok),
         'qualified_seeds_showing_every_directional_effect':sum(all_contrasts),
         'favorable_seed_count_by_arm':dict(positive),'mechanism_specificity_gate_passed':bool(passed),
         'mean_final_heldout_treatment_effects':effects,'final_group_means_by_seed_and_arm':report,
         'only_fixed_output_representation_changed_at_equal_displacement':True}
    write_json(ROOT/'aggregate-receipt.json',out)
    print('Completed sealed held-out Fourier and matched-displacement mechanism assay.')


if __name__=='__main__':
    os.umask(0o077)
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('gate','prepare-directions','open-final'))
    args=parser.parse_args()
    plan=read_plan()
    reference=configured_runtime(plan)
    if args.mode=='gate':
        gate(plan)
    elif args.mode=='prepare-directions':
        prepare(plan,reference)
    else:
        open_final(plan,reference)
