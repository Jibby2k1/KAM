#!/usr/bin/env python3
"""Verify the sealed generated-only revision holdout, or rerun with a split-access audit."""

import argparse
import ast
from collections import Counter
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys

REPO=Path(__file__).resolve().parents[1]
RESULTS=REPO/'results/general_benchmarks_evidence_loss'
PREFIX='ld-generated-revision-retained-holdout'
SOURCE=REPO/'scripts/replay_inputs/generated_revision_retained_holdout/run.py'
PROTOTYPE=REPO/'scripts/replay_inputs/persistent_revision_generated/revision_smoke.py'
DIAGNOSTIC=REPO/'scripts/replay_inputs/generated_revision_retained_diagnosis/diagnose.py'
HASHES={
    'protocol':'3941ccae477da3892fad5ecfa939b5d611f2a37dc5ae6e827cff10b1f1ca6eae',
    'execution-lock':'daa778b6d42fc1b76ca9ce0fd30586833990c758d1634713c368dfe1cf591115',
    'fit-seal':'fb9b0c0f6af001e1c1fa5996845657dcd6c951d11e69f912f951b0e022c84369',
    'summary':'774fc6790890e8c3677a1933d85a05b2da2c5352a060b533c265dca96a0dce68',
}
SOURCE_SHA='09b4af3d72791ad03e00b55de76ceea1a3af6f062b10008872ab3b455532baa6'
AUDIT_SHA='cd07dc42acca73f383a964d48ade1fe005bd8604271a3544d187d4786cf2865e'
PROVENANCE_SHA='1a2652a719a7cca3ce5721862690606e6e26eaa58f1253b3c73b5941f2b19dd7'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path,payload):
    path.write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+'\n')


def static_access_check():
    tree=ast.parse(SOURCE.read_text())
    commands={fn.name:fn for fn in tree.body if isinstance(fn,ast.FunctionDef)}
    calls=lambda name,target:[node for node in ast.walk(commands[name]) if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id==target]
    entry=commands['hidden_panel'].body[0]
    assert isinstance(entry,ast.Assert)
    assert ast.unparse(entry.test)=="split in ('train', 'development') or (split == 'test' and test_allowed)"
    fit_panels=calls('fit','hidden_panel')
    assert [call.args[2].value for call in fit_panels]==['train','development'] and all(not call.keywords for call in fit_panels)
    all_generation=[name for name,node in commands.items() if any(isinstance(c,ast.Call) and isinstance(c.func,ast.Attribute)
        and c.func.attr=='example' for c in ast.walk(node))]
    assert all_generation==['hidden_panel']
    token,=calls('score','hidden_panel'); gate,=calls('score','authenticate')
    assert gate.lineno<token.lineno and token.args[2].value=='test'
    assert len(token.keywords)==1 and token.keywords[0].arg=='test_allowed' and token.keywords[0].value.value is True
    assert not calls('fit','score')
    return {'fit_materializes_train_development_only':True,'test_payload_builder_has_an_explicit_gate':True,
            'authenticate_precedes_test_materialization':True}


def verify():
    inputs={k:RESULTS/f'{PREFIX}-{k}.json' for k in HASHES}
    for kind,path in inputs.items():
        assert digest(path)==HASHES[kind],path
    access=RESULTS/f'{PREFIX}-access-audit.json'; provenance=RESULTS/f'{PREFIX}-provenance.json'
    assert digest(access)==AUDIT_SHA and digest(provenance)==PROVENANCE_SHA
    audited, custody=read(access),read(provenance)
    assert audited['fitting_episode_builds']=={'train':64,'development':24,'test':0}
    assert audited['all_twelve_checkpoints_authenticated_before_scoring'] and audited['scoring_test_episodes']==64
    assert audited['all_endpoint_scores_collisions_and_byte_audits_reproduced']
    assert custody['independent_replay']['twelve_parameter_archive_byte_hash_matches']==12
    spec,lock,fits,result=(read(inputs[n]) for n in ('protocol','execution-lock','fit-seal','summary'))
    assert lock['split_manifest_sha256']==result['registered_split_sha256']==HASHES['protocol']
    assert fits['execution_lock_sha256']==result['execution_lock_sha256']==HASHES['execution-lock']
    assert result['fit_seal_sha256']==HASHES['fit-seal'] and fits['test_payloads_opened'] is False
    assert digest(SOURCE)==lock['source_sha256']['runner']==SOURCE_SHA
    assert digest(DIAGNOSTIC)==lock['source_sha256']['diagnostic']
    assert digest(PROTOTYPE)==lock['source_sha256']['prototype']==spec['prototype_source_sha256']
    assert result['audit']['test_payloads_opened_after_all_twelve_fits_sealed']
    panels=set(); keys=set()
    for partition,n in (('train',64),('development',24),('test',64)):
        split=spec['splits'][partition]; episodes=split['episodes']
        assert len(episodes)==split['episode_count']==n and split['views']==n*5
        raw=(json.dumps(episodes,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
        assert sha256(raw).hexdigest()==split['ordered_seed_target_sha256']
        seed_ids={x['episode_seed'] for x in episodes}; queries={x['query_address_hex'] for x in episodes}
        assert len(seed_ids)==len(queries)==n and not panels.intersection(seed_ids) and not keys.intersection(queries)
        panels.update(seed_ids); keys.update(queries)
    assert set(fits['fits'])=={f'{s}-{arm}' for s in lock['paired_fit_seeds'] for arm in lock['learned_arms']}
    assert len({row['train_data_sha256'] for row in fits['fits'].values()})==len({row['dev_data_sha256'] for row in fits['fits'].values()})==1
    assert result['test_data_sha256'] not in {x[k] for x in fits['fits'].values() for k in ('train_data_sha256','dev_data_sha256')}
    zero_joint=sha256(bytes(result['fresh_test_cases'])).hexdigest()
    rounding=[]; cell={}
    for seed,arms in result['fitted_results'].items():
        assert len({fits['fits'][f'{seed}-{name}']['schedule_sha256'] for name in arms})==1
        cell[seed]={}
        for name,arm in arms.items():
            fit=fits['fits'][f'{seed}-{name}']
            assert fit['checkpoint_sha256']==arm['checkpoint_sha256'] and fit['dev_curve']==arm['validation_curves']
            assert fit['exposure_views']==256*40 and fit['learnable_parameters']==32049
            assert 0<=arm['max_dirty_bytes']<=arm['attempted_bytes_per_event']<=8
            assert arm['independent_serialization']['same_exact_decisions']
            changed=320-arm['independent_serialization']['same_state_rows']
            if changed:
                rounding.append({'seed':int(seed),'arm':name,'state_rows_different':changed,
                                 'max_abs_logit_difference':arm['independent_serialization']['max_abs_logits_delta'],
                                 'exact_decisions_unchanged':True})
            if name in ('original','append_raw','query_only'):
                assert arm['scores']['joint_cases']==0 and arm['test_joint_per_episode_sha256']==zero_joint
            cell[seed][name]={'joint_cases':arm['scores']['joint_cases'],'exact_views':arm['scores']['exact_views'],
                              'conflicting_signature_groups':arm['distinct_state_check']['different_label_collision_groups']}
    assert result['primary']['append_raw_minus_original_joint_cases_absolute_mean']==0.
    assert result['primary']['paired_95']==[0.,0.] and not result['primary']['passes']
    assert result['exact_typed_oracle']['joint_cases']==64 and result['exact_typed_oracle']['exact_views']==320
    assert result['query_only_signature_ceiling']['exact_view_ceiling_by_signature']==192
    assert len(rounding)==1 and rounding[0]['arm']=='original' and rounding[0]['state_rows_different']==1
    return spec,result,{'protocol':'kam-generated-revision-retained-holdout-public-verification-v1',
                        'receipt_sha256':HASHES,'static_split_access_audit':static_access_check(),
                        'raw_append_primary_gate_passed':False,'raw_append_joint_improvement':0.,
                        'serialized_rounding_disclosure':rounding,'per_seed':cell}


def replay(spec,original,work):
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[key]='1'
    sys.path.insert(0,str(REPO))
    module_spec=importlib.util.spec_from_file_location('retained_holdout_frozen',SOURCE)
    runner=importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(runner)
    runner.BASE=REPO; runner.SPEC=RESULTS/f'{PREFIX}-protocol.json'; runner.PROTOTYPE=PROTOTYPE; runner.DIAG=DIAGNOSTIC
    by_seed={item['episode_seed']:key for key,split in spec['splits'].items() for item in split['episodes']}
    visits=Counter(); access={'phase':None,'authenticated':False}
    import_original, authenticate=runner.import_file,runner.authenticate

    def audited_import(name,path):
        result=import_original(name,path)
        if name=='revision_generated':
            generate=result.example
            def example(seed):
                observed=by_seed[seed]; phase=access['phase']
                assert phase=='fit' and observed in ('train','development') or (
                    phase=='score' and access['authenticated'] and observed=='test'), (phase,observed)
                visits[(phase,observed)]+=1
                return generate(seed)
            result.example=example
        return result

    def audited_authenticate(*args):
        result=authenticate(*args)
        assert len(result['fits'])==12
        access['authenticated']=True
        return result

    runner.import_file=audited_import; runner.authenticate=audited_authenticate
    arguments=sys.argv[:]
    try:
        for phase in ('freeze','fit','score'):
            access['phase']=phase
            sys.argv=[arguments[0],phase,str(work)]
            runner.main()
    finally:
        sys.argv=arguments
    assert visits=={('fit','train'):64,('fit','development'):24,('score','test'):64}
    fresh=read(work/'test-summary.json'); comparable=('scores','distinct_state_check','independent_serialization','max_dirty_bytes')
    assert fresh['primary']==original['primary'] and fresh['exact_typed_oracle']==original['exact_typed_oracle']
    science_equal=all(all(x[k]==original['fitted_results'][seed][name][k] for k in comparable)
                      for seed,arms in fresh['fitted_results'].items() for name,x in arms.items())
    write(work/'independent-test-access-audit.json',{
        'protocol':'kam-generated-revision-retained-holdout-access-audit-v1','fitting_episode_builds':{'train':64,'development':24,'test':0},
        'scoring_test_episodes':visits[('score','test')],'test_denial_during_fit':True,
        'all_twelve_checkpoints_authenticated_before_scoring':access['authenticated'],
        'all_endpoint_scores_collisions_and_byte_audits_reproduced':science_equal,
        'registered_raw_append_decision_reproduced':True,
    })
    assert science_equal, 'Endpoint results differ under this numerical backend; inspect the independent replay'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('verify','replay'))
    parser.add_argument('--work',type=Path,help='fresh directory for locally generated replay products')
    parser.add_argument('--verification',type=Path,help='optional new file for the static verification')
    a=parser.parse_args()
    if not __debug__ or sys.version_info < (3,10):
        parser.error('Use Python 3.10 or later with assertions enabled')
    spec,result,audit=verify()
    if a.verification:
        if a.verification.exists():
            parser.error('Choose a new verification path')
        write(a.verification,audit)
    print('Verified the frozen source, 12 fitted receipts, split-access order, and the null raw-append gate.',flush=True)
    if a.action=='replay':
        if not a.work:
            parser.error('replay requires --work')
        replay(spec,result,a.work.resolve())


if __name__=='__main__':
    main()
