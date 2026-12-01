"""Independently replay the selected p=31 checkpoints after final release."""
from hashlib import sha256
from itertools import product
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from coverage_fit import ROOT, PLAN_PIN, condition_list, digest, groups, hash_array, read, run_setup, sampling, write
from coverage_score import checkpoint_model, crossed, seal


def independent_groups(logits,y,group):
    columns=F.cross_entropy(logits,y,reduction='none').detach().cpu().double().numpy()
    picks=logits.argmax(-1).detach().cpu().numpy()==y.numpy()
    amounts=group.numpy()
    return (np.array([columns[amounts==i].mean() for i in range(50)]),
            np.array([picks[amounts==i].all() for i in range(50)]))


def check_directions(helper,model,data,prepared,raw,prefix):
    x,y,group=data
    hidden,_=helper.features(model,x)
    centered=hidden-prepared['fit_hidden_mean']
    native=model.readout.weight.detach().double()
    fourier=prepared['primary']
    removal=-(centered @ fourier @ fourier.T)
    length=torch.linalg.vector_norm(removal,dim=1)
    all_out={'native':[hidden], 'fourier':[hidden+removal]}
    for family in ('phase','random'):
        all_out[family]=[]
        for basis in prepared[family]:
            vector=-(centered @ basis @ basis.T)
            norm=torch.linalg.vector_norm(vector,dim=1)
            very_small=norm<=1e-14
            valid=torch.where(very_small[:,None],-basis[:,0],vector/norm.clamp_min(1e-14)[:,None])
            all_out[family].append(hidden+valid*length[:,None])
    for name,states in all_out.items():
        losses=np.stack([independent_groups(F.linear(value,native),y,group)[0] for value in states]).mean(0)
        np.testing.assert_allclose(losses,raw[prefix+name],atol=2e-12,rtol=0)


def replay():
    plan,base,ref=run_setup()
    import intervene as helper
    receipt=read(ROOT/'aggregate-receipt.json')
    marker=read(ROOT/'final-open-marker.json')
    manifest,pin,fits,chosen=seal(plan)
    assert receipt['plan_sha256']==marker['plan_sha256']==PLAN_PIN
    assert receipt['fit_manifest_sha256']==pin
    assert receipt['fit_and_direction_seal_sha256']==digest(ROOT/'fixed-selection-and-direction-seal.json')
    assert marker['checkpoint_and_direction_seal_sha256']==receipt['fit_and_direction_seal_sha256']
    assert receipt['final_open_marker_sha256']==digest(ROOT/'final-open-marker.json')
    assert receipt['private_final_group_metrics_sha256']==digest(ROOT/'private-final-group-metrics.npz')
    assert receipt['fourier_admitted_by_sustained_development']==chosen['fourier_admitted']
    assert receipt['high_coverage_sustained_development_paired_seeds']==chosen['high_coverage_sustained_development_paired_seeds']

    raw=dict(np.load(ROOT/'private-final-group-metrics.npz',allow_pickle=False))
    pool,dev,final=groups(plan)
    unordered=[{tuple(sorted(row)) for row in phase.tolist()} for phase in (pool,dev,final)]
    assert list(map(len,unordered))==[396,50,50] and len(set.union(*unordered))==496
    assert [hash_array(phase) for phase in (pool,dev,final)]==[manifest['unordered_groups_sha256'][phase] for phase in ('pool','development','final')]
    assert marker['shared_final_unordered_group_sha256']==hash_array(final)
    fit=base.materialize(plan['prime'],pool)
    exposure_count=0
    for seed in plan['fit_seeds']:
        stream,mask,stats=sampling(plan,pool,fit,seed)
        a,b=(stream[key].reshape(-1) for key in ('high','low'))
        x,y,group=(tensor.numpy() for tensor in fit)
        assert len(set(group[b]))==347 and len(set(group[a]))==396
        assert (y[a]==y[b]).all() and (np.sign(x[a,1]-x[a,0])==np.sign(x[b,1]-x[b,0])).all()
        source=manifest['exposure_by_paired_fit_seed'][str(seed)]
        assert all(source[name]==value for name,value in stats.items())
        exposure_count+=len(a)
        pool_id=np.column_stack((x[a,0],x[a,1]))
        assert mask[group[b]].all() and (pool_id[mask[group[a]]]==x[b[mask[group[a]]],:2]).all()
    data=base.materialize(plan['prime'],final)
    opened=0
    geometry=0
    reopened={}
    for case in condition_list(plan):
        seed,level,arm=case
        for age in plan['final_snapshot_ages']:
            model=checkpoint_model(plan,base,ref,*case,age,pin,fits[case][0])
            with torch.no_grad():
                logits=model(data[0])
            loss,hit=independent_groups(logits,data[1],data[2])
            label=f'{seed}/{level}/{arm}/{age}'
            assert np.array_equal(hit,raw[label+'/strict'])
            np.testing.assert_allclose(loss,raw[label+'/nll'],atol=0,rtol=0)
            trace=receipt['final_aggregate_by_seed_coverage_arm_age'][label]
            assert trace['strict_unordered_group_correct']==int(hit.sum()) and trace['strict_unordered_groups']==len(hit)==50
            assert abs(trace['equal_group_nll']-loss.mean())<1e-14
            reopened[label+'/nll']=loss
            reopened[label+'/strict']=hit
            opened+=1
            if chosen['fourier_admitted'] and level=='high' and age==24576 and seed in chosen['high_coverage_sustained_development_paired_seeds']:
                entry=chosen['fit_only_directions'][f'{seed}/{arm}']
                vectors=torch.load(ROOT/entry['file'],map_location='cpu',weights_only=True)
                with torch.no_grad():
                    check_directions(helper,model,data,vectors,raw,f'mechanism/{seed}/{arm}/')
                geometry+=1
    # Independently verify the contrast algebra rather than importing the scorer's definitions.
    found=receipt['paired_finite_probe_contrasts']
    tested=0
    for arm in ('T1','K1'):
        for age in (6144,24576):
            for metric,units in (('strict','percentage_points'),('nll','nats')):
                scale=100 if metric=='strict' else 1
                def take(s,c,a,t):
                    return reopened[f'{s}/{c}/{a}/{t}/{metric}'].astype(float)
                hi_lo=[scale*(take(s,'high',arm,age)-take(s,'low',arm,age)) for s in plan['fit_seeds']]
                target=found[f'coverage_high_minus_low/{arm}/{age}'][units]
                assert crossed(hi_lo)==target
                tested+=1
    for level in ('low','high'):
        for arm in ('T1','K1'):
            for metric,units in (('strict','percentage_points'),('nll','nats')):
                scale=100 if metric=='strict' else 1
                layout=lambda s,age:reopened[f'{s}/{level}/{arm}/{age}/{metric}'].astype(float)
                paired=[scale*(layout(seed,24576)-layout(seed,6144)) for seed in plan['fit_seeds']]
                assert crossed(paired)==found[f'exposure_long_minus_early/{arm}/{level}'][units]
                tested+=1
    assert opened==24 and tested==16
    assert geometry==(len(chosen['fit_only_directions']) if chosen['fourier_admitted'] else 0)
    output={'protocol':plan['protocol'],'plan_sha256':PLAN_PIN,'verified_aggregate_sha256':digest(ROOT/'aggregate-receipt.json'),
            'verified_prespecified_endpoints_and_direction_seal_sha256':digest(ROOT/'fixed-selection-and-direction-seal.json'),
            'private_group_metric_receipt_sha256':receipt['private_final_group_metrics_sha256'],
            'verification_program_sha256':digest(Path(__file__)),'total_cross_coverage_exact_label_and_orientation_matches_across_seed_schedule_pairs':exposure_count,
            'exact_checkpoint_and_per_group_final_metric_replays':opened,'independently_reformed_primary_and_exposure_confidence_intervals':tested,
            'equal_displacement_interventions_independently_replayed':geometry,'prior_protected_artifacts_loaded':0}
    write(ROOT/'independent-replay-receipt.json',output)
    print('All 24 final snapshots and 16 contrast coordinates independently verified.')


if __name__=='__main__':
    os.umask(0o077)
    replay()
