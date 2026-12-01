#!/usr/bin/env python3
"""Verify the generated latest-event endpoint and recompute its sealed paired gate."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify(work,source):
    manifest,fit,endpoint=(read(work/f'{name}.json') for name in ('manifest','fit-seal','endpoint'))
    assert manifest['study_source_sha256']==digest(source)
    assert fit['manifest_sha256']==endpoint['manifest_sha256']==digest(work/'manifest.json')
    assert endpoint['fit_seal_sha256']==digest(work/'fit-seal.json')
    assert fit['pretest_panel_access']=={'train':64,'development':24} and not fit['test_generated']
    assert endpoint['test_access_after_nine_fit_authentication']=={'development':24,'test_id':48,'test_ood':48}
    assert all(v<=8 for v in endpoint['test_max_dirty_bytes'].values())
    assert len(set(endpoint['panel_sha256'].values()))==2
    keys=set(); seeds=set()
    for _,part in manifest['data_splits'].items():
        records=part['episodes']; ks={r['key'] for r in records}; ss={r['seed'] for r in records}
        assert len(records)==len(ks)==len(ss)==part['episode_count']
        assert keys.isdisjoint(ks) and seeds.isdisjoint(ss)
        keys.update(ks);seeds.update(ss)
    assert len(keys)==len(seeds)==184
    fit_seeds=manifest['fit']['seeds']; conditions=manifest['arms']; views=manifest['views']; latest=manifest['primary_views']
    assert set(fit['rows'])=={f'{seed}-{name}' for seed in fit_seeds for name in conditions}
    for seed in fit_seeds:
        rows=[fit['rows'][f'{seed}-{name}'] for name in conditions]
        assert len({r['ordered_batch_sha256'] for r in rows})==1
        assert all((r['fit_steps'],r['label_exposure'])==(256,10240) for r in rows)
        if (work/f'{seed}-{conditions[0]}.pt').exists():
            for row in rows:
                file=f'{seed}-{row["mode"]}.pt';assert digest(work/file)==row['checkpoint_sha256']
        assert set(fit['validation_curves'][str(seed)])=={'0','64','128','256'}
    r=endpoint['primary']; hist=r['paired_delta_histogram_in_units_of_one_third']; all_patterns=[tuple(p['fit_delta_vector']) for p in hist]
    assert all_patterns==sorted(set(all_patterns)) and sum(p['episode_count'] for p in hist)==48
    assert all(len(v)==3 and all(type(x) is int and -3<=x<=3 for x in v) for v in all_patterns)
    matrix=np.array([p['fit_delta_vector'] for p in hist for _ in range(p['episode_count'])],dtype=np.float64).T/3
    rng=np.random.default_rng(199087); s=rng.integers(0,3,size=(20000,3)); e=rng.integers(0,48,size=(20000,48))
    paired=matrix[s[:,:,None],e[:,None,:]].mean(axis=(1,2)); ci=list(map(float,np.quantile(paired,[.025,.975])))
    point=float(matrix.mean()); by=matrix.mean(axis=1)
    assert np.isclose(r['ood_exact_latest_effect'],point,rtol=0,atol=1e-15) and r['paired_95']==ci
    assert np.allclose(r['same_order_per_seed_effects'],by,rtol=0,atol=1e-15)
    ratios={}; false=0
    for i,seed in enumerate(map(str,fit_seeds)):
        entry=endpoint['by_seed'][seed]
        for distribution in ('id','ood'):
            tables=entry[distribution]
            for name,arm in tables.items():
                expected=arm['exact_slot_by_view']; assert set(expected)==set(views)
                assert arm['exact_slots_total']==sum(expected[v]['slot_exact'] for v in views)
                assert arm['exact_answers_total']==sum(expected[v]['answer_exact'] for v in views)
                assert arm['latest_slot_primary_count']==sum(expected[v]['slot_exact'] for v in latest)
                assert arm['never_observed_exact_null']==expected['absent']['slot_exact']
                assert arm['never_observed_false_presence']==48-expected['absent']['presence_exact']
                assert arm['selected_target_tombstone_correct']==expected['tombstone']['slot_exact']
                assert arm['target_tombstone_emits_absence']==expected['tombstone']['presence_exact']
                assert arm['restored_payload_correct']==expected['restore']['answer_exact']
            assert tables['exact_byte_key']['exact_slots_total']==tables['exact_byte_key']['exact_answers_total']==240
        a=entry['ood']['unconstrained']; b=entry['ood']['key_score_then_latest']
        gap=(b['latest_slot_primary_count']-a['latest_slot_primary_count'])/144
        assert np.isclose(gap,by[i],rtol=0,atol=1e-15)
        false+=b['never_observed_false_presence']-a['never_observed_false_presence']
        timing=entry['development_cpu_timing']
        assert timing['rows_per_batch']==40 and timing['timed_blocks_per_arm']==12
        assert all(len(v)==12 and min(v)>0 for v in timing['wall_us_per_batch'].values())
        assert timing['median_wall_us_per_batch']=={k:median(v) for k,v in timing['wall_us_per_batch'].items()}
        ratios[seed]=timing['median_wall_us_per_batch']
    guard=false/144
    assert r['ood_never_observed_false_presence_difference']==guard
    expected={'minimum_gain':point>=.05,'positive_in_two_seeds':bool((by>0).sum()>=2),
              'positive_lower_paired_bound':ci[0]>0,'never_observed_false_presence_guardrail':guard<=.02}
    assert r['gates']==expected and r['passes']==all(expected.values())
    ast_funcs={n.name:n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef)}
    calls=lambda name,target:[c for c in ast.walk(ast_funcs[name]) if isinstance(c,ast.Call) and isinstance(c.func,ast.Name) and c.func.id==target]
    assert [v.args[1].value for v in calls('fit','panel')]==['train','development']
    gate,=calls('endpoint','checked_fit'); openings=calls('endpoint','panel')
    assert gate.lineno<min(v.lineno for v in openings) and [v.args[1].value for v in openings]==['development','test_id','test_ood']
    return {'protocol':'kam-generated-latest-event-routing-v1-verification','manifest_sha256':digest(work/'manifest.json'),
            'fit_seal_sha256':digest(work/'fit-seal.json'),'endpoint_sha256':digest(work/'endpoint.json'),
            'source_sha256':digest(source),'independent_panel_keys':len(keys),'all_nine_fit_exposure_and_order_verified':True,
            'fit_source_only_materializes_train_and_development':True,'registered_primary_recomputed':True,
            'paired_test_95':ci,'primary_effect':point,'passed':r['passes'],'gates':expected,
            'development_cpu_timing_verified':True}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('work',type=Path);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path);a=p.parse_args()
    v=verify(a.work,a.source)
    if a.output:
        assert not a.output.exists();a.output.write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print('Verified frozen source, fit seal, timing, and independent paired decision.')

if __name__=='__main__':main()
