#!/usr/bin/env python3
"""Verify the archived slot/copy study and recompute its registered paired gate."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results/general_benchmarks_evidence_loss'
PREFIX='ld-generated-revision-slot-copy'
PACKAGE=ROOT/'scripts/replay_inputs/generated_revision_slot_copy'
RUNNER=PACKAGE/'run_study.py'
PRE_REGISTERED='fbe1896e1a057cfa13bba6fdfdc5ee870c2b2ecc1d80b0638533b8929a06d7e2'
PROVENANCE='dd656b9ed6f39fb911231a97cfa909e59a608098689555deabdfa3b1c12ecbcf'
RECEIPT_SHA={
    'execution-lock':'dfcf30318093af9c27a1a50b27a3e2ad4f7ff04b4364897d92f6164ea1a38a06',
    'fit-seal':'e4aa6058ecc52ca4d4c0921460662b4bf69783468e525ef571db94ebc8590650',
    'summary':'4c24c30ed654d79d80717d48e44836d9fcb05f6b92ba017bd374b1880052f8bb',
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def audit_source():
    tree=ast.parse(RUNNER.read_text())
    func={node.name:node for node in tree.body if isinstance(node,ast.FunctionDef)}
    def calls(name,target):
        return [n for n in ast.walk(func[name]) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id==target]
    assert [n.args[3].value for n in calls('fit','materialize')]==['train','development']
    gate,=calls('score','seal_check'); test,=calls('score','materialize')
    assert gate.lineno<test.lineno and test.args[3].value=='test'
    assert [k.arg for k in test.keywords]==['approved_test'] and test.keywords[0].value.value is True
    return {'fit_components':9,'development_scoring_ages':[0,64,128,256],
            'test_materialization_follows_checkpoint_gate':True}


def verify():
    register=RESULTS/f'{PREFIX}-protocol.json'
    assert digest(register)==PRE_REGISTERED
    spec=load(register)
    provenance=RESULTS/f'{PREFIX}-provenance.json'
    assert digest(provenance)==PROVENANCE
    bundle=load(provenance)
    for kind,signature in bundle['receipt_sha256'].items():
        assert digest(RESULTS/f'{PREFIX}-{kind}.json')==signature
    for path,signature in bundle['source_sha256'].items():
        assert digest(ROOT/path)==signature
    access=load(RESULTS/f'{PREFIX}-access-audit.json')
    assert access['exact_checkpoint_archive_digests']==9 and access['dev_tables_test_tables_and_primary_reproduced']
    phases=access['fresh_instrumented_replay']
    assert phases['fit']['episodes']=={'train':32,'development':16} and not phases['fit']['checkpoints_authenticated']
    assert phases['score']['episodes']=={'test':32} and phases['score']['checkpoints_authenticated']
    diagnostic=load(RESULTS/f'{PREFIX}-development-recency.json')
    assert diagnostic['split_used']=='development' and diagnostic['posthoc'] and diagnostic['test_episode_builds']==0
    for filename,signature in spec['source_sha256'].items():
        path=ROOT/filename
        assert digest(path)==signature,path
    evidence={key:RESULTS/f'{PREFIX}-{key}.json' for key in RECEIPT_SHA}
    for key,path in evidence.items():
        assert digest(path)==RECEIPT_SHA[key],path
    lock,seal,result=(load(evidence[n]) for n in ('execution-lock','fit-seal','summary'))
    assert lock['preregistration_sha256']==result['predeclared_manifest_sha256']==PRE_REGISTERED
    assert lock['runner_sha256']==digest(RUNNER)
    assert seal['execution_lock_sha256']==result['execution_lock_sha256']==RECEIPT_SHA['execution-lock']
    assert result['fit_seal_sha256']==RECEIPT_SHA['fit-seal'] and not seal['test_payloads_opened']
    assert seal['episode_materialization_before_seal']=={'train':32,'development':16}
    assert result['audit']['all_nine_checkpoints_verified_before_generating_test_payloads']
    assert result['audit']['deterministic_copy_exact_iff_right_slot_on_all_final_rows']
    assert len(seal['components'])==9
    seeds=lock['fit_seeds']
    delta=result['primary']; hist=delta['paired_episode_delta_histogram_units_of_one_eighth']
    vectors=[tuple(x['fit_seed_delta_vector']) for x in hist]
    assert vectors==sorted(set(vectors)) and sum(x['episode_count'] for x in hist)==32
    assert all(len(v)==3 and all(type(x) is int and -8<=x<=8 for x in v) for v in vectors)
    by_case=np.array([row['fit_seed_delta_vector'] for row in hist for _ in range(row['episode_count'])],dtype=np.float64).T/8
    assert by_case.shape==(3,32)
    rng=np.random.default_rng(188233)
    fs=rng.integers(0,3,size=(20000,3)); ep=rng.integers(0,32,size=(20000,32))
    b=by_case[fs[:,:,None],ep[:,None,:]].mean((1,2))
    low,high=map(float,np.quantile(b,[.025,.975])); pts=by_case.mean(axis=1); point=float(pts.mean())
    assert delta['isolated_minus_full_context_on_exact_route']==point and delta['paired_95']==[low,high]
    assert [delta['paired_deltas_by_fit_seed'][str(s)] for s in seeds]==pts.tolist()
    assert delta['at_least_five_points']==(point>=.05)
    assert delta['favorable_two_of_three']==bool(np.sum(pts>0)>=2) and delta['lower_bound_strictly_positive']==(low>0)
    assert delta['passes']==bool(point>=.05 and np.sum(pts>0)>=2 and low>0)
    tally={}
    for i,seed in enumerate(map(str,seeds)):
        states=[seal['components'][f'{seed}-{x}'] for x in lock['trained_components']]
        assert len({rec['same_minibatch_schedule_sha256'] for rec in states})==1
        assert all(rec['optimizer_steps']==256 and rec['view_exposure']==10240 for rec in states)
        curves=seal['development_only_curves'][seed]
        assert set(curves)=={'0','64','128','256'}
        for measurement in [*curves.values(),result['test_crossed_tables'][seed]]:
            slots=measurement['learned_route']['slots']; truth=measurement['exact_route']['slots']
            assert truth['rows']==truth['slot_correct']==measurement['exact_route']['readers']['byte_copy']['exact_views']
            assert slots['slot_correct']==measurement['learned_route']['readers']['byte_copy']['exact_views']
            assert slots['same_slot_on_both_payload_remaps_cases']==truth['rows']//10
            assert truth['withheld_correct_null']==truth['rows']//5
            for router in ('learned_route','exact_route'):
                readers=measurement[router]['readers']
                assert readers['byte_copy']['presence_bce_all_rows'] is None
                assert all(readers[r]['presence_bce_all_rows']>=0 for r in ('isolated_bits','full_context'))
        test=result['test_crossed_tables'][seed]; early=curves['256']; full=test['exact_route']['readers']['full_context']
        isolate=test['exact_route']['readers']['isolated_bits']; route=test['learned_route']['slots']
        assert (isolate['present_payload_exact']-full['present_payload_exact'])/256==pts[i]
        tally[seed]={'exact_route_present_payload_copies':{x:r['present_payload_exact'] for x,r in test['exact_route']['readers'].items()},
            'learned_route_slots':route['slot_correct'],'learned_latest_after_slots':route['slot_correct_by_view']['after'],
            'learned_nulls_correct':route['withheld_correct_null'],
            'development_learned_latest_after_slots':early['learned_route']['slots']['slot_correct_by_view']['after']}
    return {'protocol':'kam-generated-revision-slot-copy-public-audit-v1','preregistered_manifest_sha256':PRE_REGISTERED,
            'receipt_sha256':RECEIPT_SHA,'static_split_guard':audit_source(),'prespecified_gate':{'estimator':point,
                'paired_95':[low,high],'passed':delta['passes']},'by_seed':tally}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path);a=parser.parse_args()
    if not __debug__ or sys.version_info<(3,10):
        parser.error('Use Python 3.10 or newer with assertions enabled')
    evidence=verify()
    if a.output:
        if a.output.exists(): parser.error('Choose a fresh verification filename')
        a.output.write_text(json.dumps(evidence,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print('Verified the nine-fit seal, the archived development curves, and the registered paired test gate.')

if __name__=='__main__':
    main()
