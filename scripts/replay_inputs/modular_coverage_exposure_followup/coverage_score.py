"""Seal fixed developmental endpoints and score the common p=31 final groups."""
import argparse
from collections import defaultdict
from itertools import product
import os
from pathlib import Path

import numpy as np
import torch

from coverage_fit import (ROOT, PLAN_PIN, condition_list, digest, fit_path, groups, hash_array,
                          manifest, read, run_setup, sampling, weight_path, write)

BOOT_SEED=91172003
BOOT_DRAWS=4000


def fits(p):
    lock,pin=manifest(p)
    records={}
    paths={fit_path(s,c,a).name for s,c,a in condition_list(p)}
    assert {path.name for path in ROOT.glob('fit-*.json')}==paths
    expected={weight_path(*case,age).name for case in condition_list(p) for age in p['final_snapshot_ages']}
    assert {path.name for path in ROOT.glob('checkpoint-*.pt')}==expected
    for seed,coverage,arm in condition_list(p):
        f=fit_path(seed,coverage,arm)
        r=read(f)
        assert (r['seed'],r['coverage'],r['arm'],r['frozen_manifest_sha256'],r['plan_sha256'])==(seed,coverage,arm,pin,PLAN_PIN)
        e=lock['exposure_by_paired_fit_seed'][str(seed)]
        assert r['coverage_specific_exposure_order_sha256']==e['train_sequences_by_coverage_sha256'][coverage]
        assert r['ordered_labels_and_orientation_pins']==[e['shared_label_order_sha256'],e['shared_orientation_order_sha256']]
        assert r['parameters']==lock['starting_parameter_counts'][arm]
        assert r['trained_updates']==p['maximum_total_steps'] and r['matched_label_exposures']==r['trained_updates']*p['batch_size']
        assert not r['final_examples_or_labels_materialized']
        ages=r['fit_and_development_ages']
        assert set(map(int,ages))==set(p['validation_ages'])
        assert all(value['fit']['groups']==e['fit_groups_by_coverage'][coverage] and value['development']['groups']==50 for value in ages.values())
        for age in p['final_snapshot_ages']:
            file=weight_path(seed,coverage,arm,age)
            assert digest(file)==r['checkpoint_sha256_by_ordinal'][str(age)]
        records[seed,coverage,arm]=(r,digest(f))
    return lock,pin,records


def qualified_dev(record):
    fits=record['fit_and_development_ages']
    return (fits['24576']['fit']['strict_group_accuracy']>=.99 and
            min(fits[key]['development']['strict_group_accuracy'] for key in ('12288','24576'))>=.90)


def checkpoint_model(p,base,ref,seed,coverage,arm,age,pin,record):
    expect=record['checkpoint_sha256_by_ordinal'][str(age)]
    path=weight_path(seed,coverage,arm,age)
    assert digest(path)==expect
    state=torch.load(path,weights_only=True,map_location='cpu')
    assert tuple(state['binding'])==(seed,coverage,arm,age,pin)
    model=base.model_pair(ref,p,seed,p['prime'])[0][arm]
    model.load_state_dict(state['weights'],strict=True)
    model.eval()
    return model


def select(p,base,reference):
    from intervene import (features, fourier_basis, phase_controls, verify_basis,
                           CONTROL_COUNT, RANDOM_BASIS_OFFSET, PERMUTATION_OFFSET)
    lock,pin,records=fits(p)
    pool,dev,final=groups(p)
    assert [hash_array(x) for x in (pool,dev,final)]==[lock['unordered_groups_sha256'][k] for k in ('pool','development','final')]
    good=[seed for seed in p['fit_seeds'] if all(qualified_dev(records[seed,'high',arm][0]) for arm in p['paired_arms'])]
    admit=len(good)>=2
    fitting=base.materialize(p['prime'],pool)
    directions={}
    if admit:
        for seed in good:
            phase=phase_controls(seed,p['prime'])
            generator=torch.Generator().manual_seed(seed+RANDOM_BASIS_OFFSET)
            rand=[torch.linalg.qr(torch.randn((32,6),dtype=torch.float64,generator=generator),mode='reduced')[0]
                  for _ in range(CONTROL_COUNT)]
            for basis in rand:
                verify_basis(basis)
            for arm in p['paired_arms']:
                previous=records[seed,'high',arm][0]
                model=checkpoint_model(p,base,reference,seed,'high',arm,24576,pin,previous)
                hidden,_=features(model,fitting[0])
                fourier,modes=fourier_basis(hidden,fitting[1],p['prime'])
                shuffled=[fourier_basis(hidden,row[fitting[1]],p['prime']) for row in phase]
                target=ROOT/f'fit-only-directions-{seed}-{arm}.pt'
                with target.open('xb') as file:
                    torch.save({'fit_hidden_mean':hidden.mean(0),'primary':fourier,'random':torch.stack(rand),
                                'phase':torch.stack([pair[0] for pair in shuffled])},file)
                directions[f'{seed}/{arm}']={'file':target.name,'sha256':digest(target),'fit_only_frequencies':modes,
                    'phase_corruptions_sha256':hash_array(phase.numpy()),'phase_fit_only_frequencies':[pair[1] for pair in shuffled]}
    assert len(directions)==(2*len(good) if admit else 0)
    write(ROOT/'fixed-selection-and-direction-seal.json',{
        'protocol':p['protocol'],'plan_sha256':PLAN_PIN,'frozen_manifest_sha256':pin,'endpoint_runner_sha256':digest(Path(__file__)),
        'all_fit_receipts':{fit_path(*case).name:value[1] for case,value in records.items()},
        'all_fixed_checkpoint_sha256':{weight_path(*case,int(age)).name:key for case,value in records.items()
                     for age,key in value[0]['checkpoint_sha256_by_ordinal'].items()},
        'shared_unordered_final_commitment':lock['unordered_groups_sha256']['final'],
        'always_score_fixed_ages_for_all_conditions':p['final_snapshot_ages'],'high_coverage_sustained_development_paired_seeds':good,
        'fourier_admitted':admit,'fit_only_directions':directions,
        'bootstrap_seed':BOOT_SEED,'bootstrap_draws':BOOT_DRAWS,
        'fourier_control_count':CONTROL_COUNT,'phase_permutation_seed_offset':PERMUTATION_OFFSET,'random_basis_seed_offset':RANDOM_BASIS_OFFSET,
        'fresh_final_examples_targets_or_outcomes_materialized':False,
    })
    print(f'Fixed 24-snapshot final evaluation sealed. Fourier admitted on development: {admit} ({len(good)}/3 high-coverage paired seeds).')


def seal(p):
    m,pin,rows=fits(p)
    chosen=read(ROOT/'fixed-selection-and-direction-seal.json')
    assert chosen['plan_sha256']==PLAN_PIN and chosen['frozen_manifest_sha256']==pin
    assert chosen['endpoint_runner_sha256']==digest(Path(__file__))
    assert chosen['always_score_fixed_ages_for_all_conditions']==p['final_snapshot_ages']
    assert chosen['all_fit_receipts']=={fit_path(*case).name:r[1] for case,r in rows.items()}
    assert not chosen['fresh_final_examples_targets_or_outcomes_materialized']
    for name,hash_pin in chosen['all_fixed_checkpoint_sha256'].items():
        assert digest(ROOT/name)==hash_pin
    for item in chosen['fit_only_directions'].values():
        assert digest(ROOT/item['file'])==item['sha256']
    expected=[seed for seed in p['fit_seeds'] if all(qualified_dev(rows[seed,'high',arm][0]) for arm in p['paired_arms'])]
    assert chosen['high_coverage_sustained_development_paired_seeds']==expected
    assert chosen['fourier_admitted']==(len(expected)>=2)
    return m,pin,rows,chosen


def crossed(values):
    g=np.stack(values).astype(np.float64)
    assert g.ndim==2 and g.shape[1]==50
    rng=np.random.Generator(np.random.PCG64(BOOT_SEED))
    ns,ng=g.shape
    seed=rng.integers(ns,size=(BOOT_DRAWS,ns))
    row=rng.integers(ng,size=(BOOT_DRAWS,ng))
    # Each draw uses a common group resample across every fit seed.
    x=g[seed[:,:,None],row[:,None,:]].mean(axis=(1,2))
    return {'mean':float(g.mean()),'crossed_fit_seed_and_shared_pair_group_95_percentile_interval':[float(x) for x in np.quantile(x,[.025,.975])],
            'per_paired_fit_mean':[float(value.mean()) for value in g]}


def effect_definitions(p):
    arms=p['paired_arms']; levels=p['coverage_levels']; ages=p['final_snapshot_ages']
    for arm,age in product(arms,ages):
        yield f'coverage_high_minus_low/{arm}/{age}',[(1,'high',arm,age),(-1,'low',arm,age)]
    for arm,level in product(arms,levels):
        yield f'exposure_long_minus_early/{arm}/{level}',[(1,level,arm,24576),(-1,level,arm,6144)]
    for level,age in product(levels,ages):
        yield f'architecture_K1_minus_T1/{level}/{age}',[(1,level,'K1',age),(-1,level,'T1',age)]
    for age in ages:
        yield f'architecture_by_coverage/{age}',[(1,'high','K1',age),(-1,'low','K1',age),(-1,'high','T1',age),(1,'low','T1',age)]
    for arm in arms:
        yield f'coverage_by_exposure/{arm}',[(1,'high',arm,24576),(-1,'low',arm,24576),(-1,'high',arm,6144),(1,'low',arm,6144)]


def acquisition_effects(p,raw):
    result={}
    for name,terms in effect_definitions(p):
        aggregate={}
        for metric,unit in (('strict','percentage_points'),('nll','nats')):
            sample=[]
            for seed in p['fit_seeds']:
                cell=sum(coef*raw[f'{seed}/{level}/{arm}/{age}/{metric}'].astype(np.float64)
                         for coef,level,arm,age in terms)
                assert len(cell)==50
                sample.append(cell*(100 if metric=='strict' else 1))
            aggregate[unit]=crossed(sample)
        result[name]=aggregate
    return result


def evaluate(p,base,reference):
    from intervene import mechanism
    m,pin,rows,chosen=seal(p)
    write(ROOT/'final-open-marker.json',{'plan_sha256':PLAN_PIN,
          'checkpoint_and_direction_seal_sha256':digest(ROOT/'fixed-selection-and-direction-seal.json'),
          'shared_final_unordered_group_sha256':m['unordered_groups_sha256']['final'],
          'stage':'before_materializing_final_group_labels'})
    _,_,final=groups(p)
    assert hash_array(final)==m['unordered_groups_sha256']['final']
    final=base.materialize(p['prime'],final)
    raw={}
    endpoints={}
    scores={}
    for case in condition_list(p):
        seed,level,arm=case
        r=rows[case][0]
        for age in p['final_snapshot_ages']:
            model=checkpoint_model(p,base,reference,*case,age,pin,r)
            label=f'{seed}/{level}/{arm}/{age}'
            with torch.no_grad():
                prediction=model(final[0])
                nll,hit=base.group_values(prediction,final[1],final[2])
            raw[label+'/nll']=nll.numpy()
            raw[label+'/strict']=hit.numpy()
            endpoints[label]={'strict_unordered_group_correct':int(hit.sum()),'strict_unordered_groups':len(hit),'equal_group_nll':float(nll.mean())}
            if chosen['fourier_admitted'] and seed in chosen['high_coverage_sustained_development_paired_seeds'] and level=='high' and age==24576:
                key=f'{seed}/{arm}'
                ref=chosen['fit_only_directions'][key]
                directions=torch.load(ROOT/ref['file'],weights_only=True,map_location='cpu')
                report,gaps=mechanism(model,final,directions)
                scores[key]=report
                for entry,values in gaps.items():
                    raw[f'mechanism/{key}/{entry}']=values
    effect=acquisition_effects(p,raw)
    mechanism_result=None
    if chosen['fourier_admitted']:
        good=chosen['high_coverage_sustained_development_paired_seeds']
        base_gate=all(outs['endpoints']['native']['strict_group_accuracy']>=.85 for outs in scores.values())
        mechanistic={}
        joint=[]
        for seed in good:
            both=[]
            for arm,control in product(p['paired_arms'],('random','phase')):
                pref=f'mechanism/{seed}/{arm}/'
                both.append(float((raw[pref+'fourier']-raw[pref+control]).mean())>0)
            joint.append(all(both))
        for arm,control in product(p['paired_arms'],('random','phase')):
            sample=[raw[f'mechanism/{seed}/{arm}/fourier']-raw[f'mechanism/{seed}/{arm}/{control}'] for seed in good]
            mechanistic[f'{arm}_fourier_minus_{control}']=crossed(sample)
        passed=base_gate and all(value['mean']>=.02 for value in mechanistic.values()) and sum(joint)>=2
        mechanism_result={'strict_native_group_accuracy_gate_passed':base_gate,'mechanism_specificity_gate_passed':passed,
               'paired_seeds_positive_in_all_four_contrasts':sum(joint),'fourier_mechanism_effects_nats':mechanistic,'by_seed_and_arm':scores}
    assert len(endpoints)==24
    with (ROOT/'private-final-group-metrics.npz').open('xb') as file:
        np.savez_compressed(file,**raw)
    write(ROOT/'aggregate-receipt.json',{
        'protocol':p['protocol'],'plan_sha256':PLAN_PIN,'fit_manifest_sha256':pin,
        'fit_and_direction_seal_sha256':digest(ROOT/'fixed-selection-and-direction-seal.json'),
        'final_open_marker_sha256':digest(ROOT/'final-open-marker.json'),'private_final_group_metrics_sha256':digest(ROOT/'private-final-group-metrics.npz'),
        'complete_cpu_fits':len(rows),'complete_predeclared_final_endpoints':len(endpoints),
        'shared_final_unordered_groups':50,'all_final_logits_scored_after_checkpoint_and_direction_seal':True,
        'final_aggregate_by_seed_coverage_arm_age':endpoints,'paired_finite_probe_contrasts':effect,
        'high_coverage_sustained_development_paired_seeds':chosen['high_coverage_sustained_development_paired_seeds'],
        'fourier_admitted_by_sustained_development':chosen['fourier_admitted'],'fourier_results':mechanism_result,
        'prior_protected_study_artifacts_opened':0,
    })
    print('Scored all 24 frozen final endpoints and stored aggregate-only contrasts.')


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('seal','evaluate'))
    args=parser.parse_args()
    plan,helpers,public=run_setup()
    if args.stage=='seal':
        select(plan,helpers,public)
    else:
        evaluate(plan,helpers,public)
