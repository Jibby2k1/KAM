"""Verify the finite p=31 fit negative and untouched final-split decision."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path

BASE=Path(__file__).resolve().parent
PLAN='ffbf646607726c3d0ba382cdab41546cd7fa686c6874c88ca2fb7bfd64d6e0bf'
AGGREGATE='2d8e56760a597520aea0bcd1f77878ea509905a56fcc2739fa3c07afb811a7d1'
MANIFEST='a166c416a1530418950725e86a3ba7913abf87f62f5e506fb0ff1a43ec31a808'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path,pin=None):
    if pin is not None:
        assert digest(path)==pin,path.name
    return json.loads(path.read_bytes())


def verify(private):
    site=BASE
    place=site if private else site/'fit-receipts'
    result=site/'aggregate-receipt.json' if private else site.parents[2]/'results/general_benchmarks_evidence_loss/ld-modular-smallprime-fourier-acquisition.json'
    outcome=read(result,AGGREGATE)
    plan=read(site/'protocol.json',PLAN)
    manifest=read(site/'frozen-fit-manifest.json',MANIFEST)
    decision=read(site/'acquisition-decision.json',outcome['acquisition_decision_sha256'])
    replay=read(site/'fit-dev-reload-receipt.json','afdd12e4799d1a1490a40ab974ff4908de95e2b8a84e5bd47a3e2b1abf9f7c5e')
    fixture=read(site/'preflight-receipt.json',manifest['preflight_sha256'])
    intervention=read(site/'intervention-code-pre-gate-lock.json','d1e1ab60d3c7487311cf788e3cea171a717adf567d60c77163be1dd16f7b51f7')
    assert fixture['preflight_passed'] and not fixture['fresh_31_phase_data_read']
    assert fixture['toy_exact_analytic_rows']==169
    assert fixture['runner_sha256']==manifest['runner_sha256']==digest(site/'fit_study.py')
    assert decision['intervention_runner_sha256']==intervention['fourier_calibration_runner_sha256']==digest(site/'intervene.py')
    assert digest(site/'fixture_intervention.py')==intervention['fixture_code_sha256']
    assert intervention['exact_three_frequency_recovery'] and intervention['equal_displacement_and_zero_projection_fallback_verified']
    assert not intervention['fitted_study_checkpoints_or_development_metrics_opened']
    assert all(row['plan_sha256']==PLAN for row in (manifest,decision,outcome))
    assert not any(row['final_features_or_labels_materialized'] for row in (manifest,decision,outcome))
    assert decision['fit_manifest_sha256']==MANIFEST
    assert replay['fit_manifest_sha256']==MANIFEST and replay['acquisition_decision_sha256']==outcome['acquisition_decision_sha256']
    assert replay['replay_code_sha256']==digest(site/'replay_endpoints.py')
    assert replay['exact_checkpoint_reload_and_endpoint_metric_matches']==6
    assert replay['separate_split_order_and_unordered_nonoverlap_rechecked_for_seed_pairs']==3
    assert replay['all_fit_and_development_6144_metrics_equal'] and not replay['final_features_or_labels_materialized']
    assert outcome['complete_verified_fits']==6==decision['complete_verified_fits']
    assert set(decision['fit_receipt_sha256'])=={f'fit-{s}-{a}.json' for s,a in product(plan['fit_seeds'],plan['ordered_arms'])}
    assert decision['parameter_counts']=={'K1':15457,'T1':15424}==manifest['model_parameter_counts']
    parameter_difference=(15457-15424)/15457
    assert parameter_difference<plan['model']['max_relative_parameter_difference']
    qualified={}
    counts={}
    raw={}
    for seed,arm in product(plan['fit_seeds'],plan['ordered_arms']):
        group=manifest['phases_by_fit_seed'][str(seed)]
        assert len({group[f'groups_{name}'] for name in ('fit','development','final')})==3
        path=place/f'fit-{seed}-{arm}.json'
        file=read(path,decision['fit_receipt_sha256'][path.name])
        assert (file['seed'],file['arm'],file['manifest_sha256'])==(seed,arm,MANIFEST)
        assert file['shared_training_order_sha256']==group['shared_training_order_sha256']
        assert file['matched_training_labels']==786432 and file['matched_optimizer_updates']==6144
        assert file['parameters']==manifest['model_parameter_counts'][arm]
        assert not file['final_features_or_labels_materialized']
        ages=file['ages']
        assert len(ages)==len(plan['learning_checkpoints']) and set(map(int,ages))==set(plan['learning_checkpoints'])
        assert all(a['training']['groups']==347 and a['development']['groups']==74 for a in ages.values())
        for at in ages.values():
            for value in at.values():
                assert math.isfinite(value['mean_group_nll']) and 0<=value['strict_group_accuracy']<=1
                count=value['strict_group_accuracy']*value['groups']
                assert abs(count-round(count))<=1e-12
        assert ages['6144']['training']['strict_group_accuracy']==1.
        assert file['cpu_seconds_training_and_metric_checks']>0
        qualified[seed,arm]=(min(ages[age]['development']['strict_group_accuracy'] for age in ('4096','6144'))>=.90)
        assert ages==decision['curve_summary_by_seed_and_arm'][str(seed)][arm]['fit_and_development_ages']
        assert decision['curve_summary_by_seed_and_arm'][str(seed)][arm]['qualified']==qualified[seed,arm]
        counts[seed,arm]=tuple(round(ages[age]['development']['strict_group_accuracy']*74) for age in ('4096','6144'))
        if private:
            raw_file=site/f'checkpoint-{seed}-{arm}.pt'
            assert digest(raw_file)==file['checkpoint_sha256']
            raw[seed,arm]=file['checkpoint_sha256']
    assert counts=={(104531,'T1'):(12,15),(104531,'K1'):(11,24),
                    (104537,'T1'):(6,10),(104537,'K1'):(0,3),
                    (104543,'T1'):(2,4),(104543,'K1'):(3,3)}
    assert not any(qualified.values()) and decision['qualified_paired_seeds']==[]
    assert not decision['passed_acquisition_gate'] and not outcome['fit_acquisition_gate_passed']
    assert not outcome['geometry_or_intervention_outcomes_opened']
    assert outcome['qualified_paired_seed_count']==0
    assert not list(site.glob('final-*')) and not list(site.glob('fit-only-directions-*')) and not (site/'direction-seal.json').exists()
    if private:
        assert len(set(raw.values()))==6
    print('Verified the six-fit p=31 acquisition negative, trajectory counts, and untouched final split.')


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--private-checkpoints',action='store_true')
    verify(parser.parse_args().private_checkpoints)
