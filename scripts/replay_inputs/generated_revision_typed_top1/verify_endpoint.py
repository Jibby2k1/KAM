#!/usr/bin/env python3
"""Verify the generated top-one guard, calibration custody, and paired decision."""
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
    names=('manifest','prefit-stale-fixture','fit-seal','calibration-seal','endpoint')
    pin={k:digest(work/f'{k}.json') for k in names}
    m,s,f,c,e=(read(work/f'{k}.json') for k in names)
    assert m['source_sha256']==digest(source)
    assert all(x['manifest_sha256']==pin['manifest'] for x in (s,f,c,e))
    assert f['prefit_fixture_sha256']==pin['prefit-stale-fixture'] and c['fit_seal_sha256']==e['fit_seal_sha256']==pin['fit-seal']
    assert e['calibration_seal_sha256']==pin['calibration-seal']
    assert s['forced_stale_matching_records_accepted_by_identity_guard']==2
    assert s['latest_control_recovers_both_reference_slots'] and s['identity_guard_wrong_presence_after_tombstone_and_restore']
    assert f['access']=={'train':64} and c['access']=={'calibration_id':16,'calibration_near':24}
    assert e['final_access']=={'test_id':32,'test_near':48,'calibration_id':16} and max(e['max_dirty_bytes'].values())<=8
    assert len({*e['endpoint_panel_sha256'].values(),c['id_sha256'],c['near_sha256'],*[r['fit_panel_sha256'] for r in f['by_seed'].values()]})==5
    keys=set();seeds=set()
    for x in m['panels'].values():
        a={i['key'] for i in x['episodes']}; b={i['seed'] for i in x['episodes']}
        assert len(a)==len(b)==x['count'] and keys.isdisjoint(a) and seeds.isdisjoint(b)
        keys.update(a); seeds.update(b)
    assert len(keys)==len(seeds)==184
    tree={n.name:n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef)}
    calls=lambda name,fn:[node for node in ast.walk(tree[name]) if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id==fn]
    assert [n.args[2].value for n in calls('fit','materialize')]==['train']
    assert [n.args[2].value for n in calls('calibration','materialize')]==['calibration_id','calibration_near']
    assert calls('calibration','authenticate_fit')[0].lineno<min(n.lineno for n in calls('calibration','materialize'))
    assert calls('score','authenticate_fit')[0].lineno<min(n.lineno for n in calls('score','materialize'))
    effect=e['primary']; cells=effect['paired_delta_histogram']; patterns=[tuple(row['fit_deltas']) for row in cells]
    assert patterns==sorted(set(patterns)) and sum(row['episodes'] for row in cells)==48
    assert all(len(x)==3 and set(x).issubset({0,1}) for x in patterns)
    data=np.array([row['fit_deltas'] for row in cells for _ in range(row['episodes'])]).T
    assert data.shape==(3,48)
    rng=np.random.default_rng(200091); fit_idx=rng.integers(0,3,size=(20000,3)); case_idx=rng.integers(0,48,size=(20000,48))
    samples=data[fit_idx[:,:,None],case_idx[:,None,:]].mean((1,2)); ci=list(map(float,np.quantile(samples,[.025,.975])))
    point=float(data.mean()); per_seed=data.mean(axis=1)
    assert effect['false_presence_reduction']==point and effect['paired_95']==ci and effect['paired_seed_effects']==per_seed.tolist()
    known_losses=[]
    for i,seed in enumerate(map(str,m['fit_seeds'])):
        fit=f['by_seed'][seed]
        assert (fit['updates'],fit['row_exposure'],fit['parameter_count'])==(256,10240,44)
        if (work/f'{seed}.pt').exists():
            assert fit['checkpoint_sha256']==digest(work/f'{seed}.pt')
        cal=c['by_seed'][seed]
        assert cal['threshold']>=0 and cal['known_query_with_event_count']==160
        assert cal['baseline_known_exact_latest']-cal['calibrated_known_exact_latest']<=3
        assert cal['near_never_observed_queries']==24
        review=e['by_seed'][seed]
        for phase,n in (('test_id',32),('test_near',48)):
            x=review[phase]
            assert x['verified_latest_scan']==x['exact_exhaustive']
            assert x['verified_top1']['never_observed_exact_null']==n and x['verified_top1']['never_observed_false_presence']==0
            assert x['exact_exhaustive']['target_tombstone_exact_slot']==x['exact_exhaustive']['never_observed_exact_null']==n
            assert x['exact_exhaustive']['known_exact_latest']==n*4
            assert x['verified_top1']['known_exact_latest']>=x['unconstrained']['known_exact_latest']
            assert all(v['target_tombstone_rows']==v['never_observed']==n for v in x.values())
        out=review['test_near'];base=out['unconstrained'];guard=out['verified_top1']
        assert base['never_observed_false_presence']/48==per_seed[i]
        known_losses.append(base['known_exact_latest']-guard['known_exact_latest'])
        timing=review['calibration_id_timing']
        assert timing['batch_rows']==40 and timing['blocks']==10
        values=timing['wall_us_per_batch_blocks']; assert set(values)==set(m['comparators'])
        assert all(len(v)==10 and min(v)>0 for v in values.values())
        assert timing['medians_us']=={k:median(v) for k,v in values.items()}
        assert timing['paired_median_delta_to_unconstrained_us']=={k:median(a-b for a,b in zip(v,values['unconstrained'],strict=True)) for k,v in values.items()}
    lost=sum(known_losses)/(48*4*3)
    tests={'mean_false_presence_reduction_at_least_25pp':point>=.25,'positive_two_seeds':bool(np.sum(per_seed>0)>=2),
           'paired_lower_above_10pp':ci[0]>.10,'known_latest_loss_no_more_than_2pp':lost<=.02}
    assert effect['known_latest_row_loss_by_seed']==known_losses and effect['known_latest_loss']==lost
    assert effect['gates']==tests and effect['passes']==all(tests.values())
    return {'protocol':'kam-generated-typed-top1-validation-v1-verification','receipt_sha256':pin,
            'static_split_and_calibration_seals_verified':True,'forced_stale_identity_counterexample_verified':True,
            'full_fidelity_control_matches_exact_exhaustive':True,'false_presence_reduction':point,'paired_95':ci,
            'known_latest_fraction_lost':lost,'gates':tests,'passed':effect['passes'],'calibration_cpu_timing_verified':True}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('work',type=Path);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path);a=p.parse_args()
    checked=verify(a.work,a.source)
    if a.output:
        assert not a.output.exists()
        a.output.write_text(json.dumps(checked,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print('Verified the generated typed-key guard, separate calibration, paired result, and timing.')

if __name__=='__main__':main()
