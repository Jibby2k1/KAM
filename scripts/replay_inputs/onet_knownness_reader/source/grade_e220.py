"""Verify seven complete E220 seals, calibrate one fixed threshold or grade held aggregates."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path

import numpy as np

from common import HERE, HEX, checked, digest, key, plan, require, write
from reader_e220 import frozen_checkpoints, source_receipt, validate_wire
from source_e220 import ROLE_NAMES, verify_release


def normalize_scores(sheets):
    # The two-way log-normalizer cancels from log P(yes) - log P(no).
    require(len(sheets)==2 and all(len(x)==8 for x in sheets) and
            all(len(p)==2 and all(isfinite(z) for z in p) for order in sheets for p in order),
            'invalid scoped binary logit sheet')
    return [(ab[0]-ab[1]+ba[1]-ba[0])*.5 for ab,ba in zip(*sheets,strict=True)]


def candidate_decision(codes,margins,threshold):
    require(len(set(codes))==len(margins)==8 and all(isfinite(s) for s in margins),'invalid complete candidate utilities')
    top=max(margins)
    winners=[i for i,s in enumerate(margins) if s==top]
    if len(winners)!=1:
        return None,True,0.0
    j=winners[0]
    second=max(v for i,v in enumerate(margins) if i!=j)
    confidence=min(top,top-second)
    return (codes[j] if threshold!='never' and confidence>threshold else None),False,confidence


def arm_files(terminal_index,role,source,pin,cfg):
    terminals=json.loads(terminal_index.read_bytes())
    arms={key(x) for x in cfg['checkpoints']}
    require(set(terminals)==arms,'input terminal index does not include all seven matched checkpoints')
    all_scores={}
    fork_pins={}
    expected_models=frozen_checkpoints(cfg)
    for arm,artifact in terminals.items():
        require(set(artifact)=={'path','sha256'} and HEX.fullmatch(artifact['sha256']),'malformed terminal seal entry')
        t=Path(artifact['path'])
        r=checked(t,artifact['sha256'])
        require(r['study']==cfg['study'] and r['role']==role and r['checkpoint']==arm and r['status']=='complete'
                and r['plan_sha256']==source['plan_sha256'] and r['protocol_sha256']==source['protocol_sha256'] and
                r['source_receipt_sha256']==pin and r['wire_sha256']==source['model_wire_sha256'] and
                r['calibration_release_sha256']==source['calibration_release_sha256'] and r['scorer_opened'] is False and
                r['actual_b8_prompts']==960 and r['model_output_reuse'] is False and r['runtime']==cfg['runtime'] and
                r['precision']=={'matmul_allow_tf32':False,'default_bf16_reduced_precision_reduction':True,'dtype':'BF16','attention':'SDPA'} and
                max(r['peak'].values())<=cfg['timing']['allocator_cap_bytes'],'checkpoint terminal or role identity changed')
        gate=checked(t.parent/'generated-admission.json',r['admission_sha256'])
        require(gate['go'] and gate['source_receipt_sha256']==pin and gate['checkpoint']==arm and
                gate['role_wire_opened'] is False and gate['clock_projection_seconds']<=cfg['timing']['max_projected_s'],
                'an unadmitted source reader was scored')
        values=checked(t.parent/'private-predictions.json',r['predictions_sha256'])
        require(values['study']==cfg['study'] and values['role']==role and values['checkpoint']==arm and
                'adapter_sha256' in values and values['adapter_sha256']==expected_models[arm]['adapter_sha256'] and
                values['source_receipt_sha256']==pin and values['wire_sha256']==source['model_wire_sha256'],
                'sealed logits have the wrong role or checkpoint')
        rows=values['scores']
        require(len(rows)==480 and len({z['query_id'] for z in rows})==480,'incomplete or duplicate model score key')
        ready={}
        for z in rows:
            require(set(z)=={'pair_id','query_id','columns_in_source_slot_order'} and HEX.fullmatch(z['query_id']) and
                    HEX.fullmatch(z['pair_id']),'wrong prediction entry shape')
            ready[z['query_id']]=(z['pair_id'],normalize_scores(z['columns_in_source_slot_order']))
        all_scores[arm]=ready
        fork_pins[arm]={'terminal_sha256':artifact['sha256'],'scores_sha256':r['predictions_sha256']}
    return all_scores,fork_pins


def frozen_query_mapping(wire,scores):
    codes={case['pair_id']:case['row_codes'] for case in wire['episodes']}
    queries={ticker:(case['pair_id'],int(repeat)) for case in wire['episodes'] for cue in case['cues']
             for repeat,ticker in cue['query_ids_by_count'].items()}
    require(len(queries)==480 and all(set(x)==set(queries) for x in scores.values()) and
            all(pair==queries[qid][0] for x in scores.values() for qid,(pair,_) in x.items()),'unregistered score row order or pairing')
    return codes,queries


def gold_after_seals(raw_path,source,codes,queries,cfg):
    require(digest(raw_path)==source['scorer_e219_sha256'],'private scorer identity changed')
    typed={}
    pairs=defaultdict(dict)
    for line in raw_path.read_bytes().splitlines():
        r=json.loads(line)
        require(set(r)=={'pair_id','query_id','view_role','exact_expected_visible_owner','source_exact_owner','major_component'},
                'unregistered private role labels')
        q=r['query_id']
        require(q in queries and q not in typed and queries[q]==(r['pair_id'],2 if r['view_role'].endswith('_repeated') else 1)
                and r['view_role'] in cfg['knownness_views'],'private query row or typed outcome order changed')
        shown=codes[r['pair_id']]
        exact=r['source_exact_owner']
        answer=r['exact_expected_visible_owner']
        require((exact if exact in shown else None)==answer and len({c[:2] for c in shown})==1
                and exact[:2]==r['major_component']==shown[0][:2] and (answer is None)==r['view_role'].startswith('absent'),
                'typed source owner visibility or major does not agree')
        typed[q]=r
        pairs[r['pair_id']][r['view_role']]=q
    require(len(typed)==480 and len(pairs)==96 and len({r['major_component'] for r in typed.values()})==11 and
            all(set(c)==set(cfg['knownness_views']) and
                typed[c['known_once']]['source_exact_owner']==typed[c['known_repeated']]['source_exact_owner'] and
                typed[c['absent_once']]['source_exact_owner']==typed[c['absent_repeated']]['source_exact_owner'] and
                typed[c['known_once']]['source_exact_owner']!=typed[c['different_owner_once']]['source_exact_owner']
                for c in pairs.values()),'exact scorer view identities do not reconcile')
    return typed,pairs


def decision_records(scores,codes,typed,pair_map,theta):
    output=[]
    for pair,qids in sorted(pair_map.items()):
        row={}
        for role,qid in qids.items():
            src=typed[qid]
            guess,tie,certainty=candidate_decision(codes[pair],scores[qid][1],theta)
            expected=src['exact_expected_visible_owner']
            row[role]=(guess,expected,tie,certainty)
        output.append((typed[qids['known_once']]['major_component'],row))
    return output


def profile(data):
    counts=defaultdict(int)
    changes=np.zeros((3,2,2),dtype=np.int64)
    correct_by_case=[]
    for _,cells in data:
        okay={view: x[0]==x[1] for view,x in cells.items()}
        vector=[]
        for k,mode in enumerate(('once','repeated')):
            present,absent=f'known_{mode}',f'absent_{mode}'
            p,a=okay[present],okay[absent]
            wrong=cells[present][0] is not None and not p
            vector.extend((p,a,p and a))
            counts[(mode,'known_exact_owner')]+=p
            counts[(mode,'absent_abstain')]+=a
            counts[(mode,'joint_exact_pair')]+=p and a
            counts[(mode,'wrong_known_owner_accepted')]+=wrong
            counts[(mode,'known_abstained')]+=cells[present][0] is None
            counts[(mode,'known_top_ties')]+=cells[present][2]
            counts[(mode,'absent_top_ties')]+=cells[absent][2]
        for k,label in enumerate(('known','absent')):
            changes[k,int(okay[label+'_once']),int(okay[label+'_repeated'])]+=1
        changes[2,int(vector[2]),int(vector[5])]+=1
        vector.append(okay['different_owner_once'])
        correct_by_case.append(vector)
    n=len(data)
    info={}
    for mode in ('once','repeated'):
        info[mode]={k:int(v) for (m,k),v in counts.items() if m==mode}
        info[mode]['pairs']=n
        info[mode]['balanced_known_owner_and_absence_accuracy']=(info[mode]['known_exact_owner']+info[mode]['absent_abstain'])/(2*n)
    info['different_visible_owner_correct']=int(sum(x[-1] for x in correct_by_case))
    info['repeat_transitions_truth_00_01_10_11']={name:changes[i].flatten().tolist() for i,name in enumerate(('known','absent','joint_pair'))}
    return info,np.array(correct_by_case,dtype=np.float64)


def select_calibration(data,cfg):
    chosen=max(range(len(cfg['threshold_grid'])),key=lambda i:(int(data[i][0]['once']['joint_exact_pair']),i))
    return cfg['threshold_grid'][chosen],data[chosen][0]


def bootstrap(values,major,rng,draws):
    # First axis stays aligned across arms and the roles in every resample.
    n=len(values)
    f=np.unique(major)
    members=[values[major==label] for label in f]
    sums=np.array([x.sum(axis=0) for x in members])
    counts=np.array([len(x) for x in members])
    fs=rng.integers(0,len(f),size=(draws,len(f)))
    s=rng.integers(0,n,size=(draws,n))
    fboot=sums[fs].sum(axis=1)/counts[fs].sum(axis=1)[:,None]
    sboot=values[s].mean(axis=1)
    return {'point':values.mean(axis=0).tolist(),'family95':np.quantile(fboot,[.025,.975],axis=0).T.tolist(),
            'paired_case95':np.quantile(sboot,[.025,.975],axis=0).T.tolist(),'families':len(f),'cases':n}


def held_report(profiles,major,cfg):
    arms=cfg['checkpoints']
    rng=np.random.default_rng(cfg['bootstrap']['seed'])
    arr=[]
    for arm in arms:
        tag=key(arm)
        arr.append(profiles[tag][1][:,2])
    matrix=np.stack(arr,axis=1)
    paired=[]
    for seed in sorted({a[0] for a in arms if a[0]}):
        k=next(i for i,a in enumerate(arms) if a[0]==seed and a[2]=='kam')
        d=next(i for i,a in enumerate(arms) if a[0]==seed and a[2]=='dot')
        paired.append(matrix[:,k]-matrix[:,d])
    differences=np.stack(paired,axis=1)
    all_values=np.concatenate([matrix,differences,differences.mean(axis=1,keepdims=True)],axis=1)
    intervals=bootstrap(all_values,np.array(major),rng,cfg['bootstrap']['draws'])
    point=intervals['point'][-1]
    lower=intervals['family95'][-1][0]
    positives=int((differences.mean(axis=0)>0).sum())
    return {'column_order':[key(x) for x in arms]+['kam_minus_dot_731201','kam_minus_dot_731211','kam_minus_dot_731221','pooled_kam_minus_dot'],
            'fixed_seeds_conditional':True,'primary_1x_joint_exact_uncertainty':intervals,'paired_seed_positive_count':positives,
            'registered_scoped_favorable_kam_effect':bool(point>=.03 and lower>0 and positives>=2)}


def main(args):
    cfg=plan()
    source=source_receipt(args.source,args.source_sha,args.role,cfg)
    if args.role=='calibration':
        require(args.decision is None and args.decision_sha is None and source['calibration_release_sha256'] is None,
                'calibration cannot use a held release')
    else:
        require(args.decision and args.decision_sha and source['calibration_release_sha256']==args.decision_sha,
                'held cohort is missing its preregistered release')
        state=verify_release(args.decision,args.decision_sha,cfg)
    scores,pins=arm_files(args.terminals,args.role,source,args.source_sha,cfg)
    visible=validate_wire(args.wire,source,cfg)
    codes,queries=frozen_query_mapping(visible,scores)
    gold,pairs=gold_after_seals(args.gold,source,codes,queries,cfg)
    env={'study':cfg['study'],'role':args.role,'protocol_sha256':digest(HERE/'PROTOCOL_E220.md'),
         'plan_sha256':digest(HERE/'plan.json'),'sealed_checkpoint_scores':pins,'geometry_lock_sha256':cfg['geometry_lock_sha256'],
         'source_receipt_sha256':args.source_sha,'scorer_opened_after_all_seals':True,'scope':'E219 exact singleton titles in or out of N=8 visible bank',
         'expected_chance_controls':{'always_abstain':{'known_exact':0.0,'absent_abstain':1.0,'balanced':.5,'joint':0.0},
                                    'uniformly_pick_one_of_eight':{'known_exact':.125,'absent_abstain':0.0,'balanced':.0625,'joint':0.0}},
         'exact_authority_ceiling':{'joint_pairs':96,'exact_typed_views':480},
         'e219_lexical_control':{'threshold':1,'known_exact':0,'absent_abstained':96,'joint_pairs':0}}
    if args.role=='calibration':
        choices={}
        for arm,table in scores.items():
            choices[arm]=select_calibration([profile(decision_records(table,codes,gold,pairs,t)) for t in cfg['threshold_grid']],cfg)
        env.update(thresholds={a:x[0] for a,x in choices.items()}, calibration_primary_selected={a:x[1] for a,x in choices.items()},
                   release_held=any(x[0]!='never' and x[1]['once']['joint_exact_pair']>0 for x in choices.values()),
                   held_model_scores_opened=False)
    else:
        outcome={a:profile(decision_records(table,codes,gold,pairs,state['thresholds'][a])) for a,table in scores.items()}
        major=[gold[q['known_once']]['major_component'] for _,q in sorted(pairs.items())]
        env.update(thresholds=state['thresholds'], held_metrics_by_checkpoint={a:x[0] for a,x in outcome.items()},
                   paired_primary=held_report(outcome,major,cfg), calibration_release_sha256=args.decision_sha)
    print(write(args.output,env,sync=True))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--role',required=True,choices=ROLE_NAMES)
    for name in ('terminals','source','wire','gold','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--source-sha',required=True)
    p.add_argument('--decision',type=Path)
    p.add_argument('--decision-sha')
    main(p.parse_args())
