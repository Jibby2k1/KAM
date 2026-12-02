"""Validate both scalar seals and original E190 arithmetic before orienting E200."""
from argparse import ArgumentParser
from collections import Counter
from math import fsum, isfinite
from pathlib import Path

import numpy as np

from common import HERE, checked, digest, key, read, require, write
from crossover import MODES
from decomposition import ANCHORS, CENTERS, FIELDS, FLAGS, branch
from grade import sort_roles
from grade_crossover import new_records as e190_records
from run_decomposition import locked

LOSS=FIELDS[:3]
CENTER_ROLES=('true_center','sham_center')
INV={'a':'b','b':'a'}
UNT='0-untouched-pretrained'


def numerical(stats,lock):
    require(set(stats)=={'closure_max_abs','both_axes_reversal_max_abs','original_fp32_f64_nll_max_abs'}
            and all(type(z) in (float,int) and isfinite(z) and z>=0 for z in stats.values())
            and max(stats['closure_max_abs'],stats['both_axes_reversal_max_abs'])<=lock['float64_numerical_max_abs_closure_error']
            and stats['original_fp32_f64_nll_max_abs']<=lock['float64_to_legacy_float32_nll_max_abs_error'],
            'numeric fixture threshold incomplete or missed')


def check_rows(values,shape,lock):
    require(len(values)==len(shape),'blinded scalar source denominator differs')
    for i,(r,(context,count)) in enumerate(zip(values,shape,strict=True)):
        require(set(r)=={'id','context_tokens','target_tokens','centers'}
                and (r['id'],r['context_tokens'],r['target_tokens'])==(i,context,count)
                and set(r['centers'])==set(CENTERS),'blinded scalar role, target count or source-order misalignment')
        for center in r['centers'].values():
            require(set(center)==set(ANCHORS),'missing blinded baseline anchor')
            for x in center.values():
                require(set(x)==set(FIELDS) and all(isinstance(z,list) and len(z)==count for z in x.values())
                        and all(type(v) is bool for field in FLAGS for v in x[field])
                        and all(type(v) in (int,float) and isfinite(v) for field in FIELDS if field not in FLAGS for v in x[field]),
                        'blinded score record outside sufficient scalar allowlist')
                closure=max(abs(a-n-b) for a,n,b in zip(*(x[k] for k in LOSS),strict=True))
                require(closure<=lock['float64_numerical_max_abs_closure_error']
                        and all(0<=x<=y for x,y in zip(x['residual_rms'],x['residual_linf'],strict=True))
                        and all(changed or observed==add
                                for changed,observed,add in zip(x['leader_changed'],x['actual_greedy_gold'],x['additive_greedy_gold'],strict=True)),
                        'invalid scalar identity, residual geometry or greedy transition')
            require(max(abs(a-b) for a,b in zip(center['aa']['actual'],center['bb']['actual'],strict=True))
                    <=lock['float64_numerical_max_abs_closure_error'],'both-axis reversal changed actual NLL contrast')


def authenticate(path,pin,cfg,lock,source,models,shape):
    term=read(path/'terminal.json')
    s=checked(path/'score-seal.json',pin)
    limits=lock['limits']
    require(term['status']=='sealed-complete' and term['held_wire_opened'] is True
            and term['score_seal_sha256']==pin and 0<term['elapsed_seconds']<=limits['physical_s']
            and s['study']==lock['study'] and s['runtime']==cfg['runtime'] and s['modes']==list(MODES)
            and s['protocol_sha256']==digest(HERE/'DECOMPOSITION_PROTOCOL.md')
            and s['lock_sha256']==digest(HERE/'DECOMPOSITION_LOCK.json')
            and s['fixture_sha256']==digest(HERE/'generated-decomposition-fixture.json')
            and s['source_receipt_sha256']==cfg['source_receipt_sha256']
            and s['same_e190_wire_sha256']==source['held_wire_sha256']
            and s['held_wire_opened_after_admission'] is True and s['scorer_roles_available'] is False
            and s['vocabulary_vectors_persisted'] is False,'incomplete or unauthorized E200 seal')
    admit=checked(path/'timing-admission.json',s['admission_sha256'])
    roster={key(x) for x in cfg['checkpoints']}
    require(admit['go'] is True and admit['held_wire_opened'] is False and admit['roles_available'] is False
            and admit['limits']==limits and admit['modes']==list(MODES)
            and 0<admit['projected_all_in_s']<=limits['max_projected_s']
            and 0<admit['peak_observed_device_bytes']<=limits['allocator_cap_bytes']
            and 0<=admit['generated_cuda_vs_cpu_sufficient_scalar_max_abs']<=lock['generated_cuda_cpu_sufficient_stat_max_error']
            and set(admit['checkpoints'])==set(s['scalar_record_sha256'])==roster,
            'generated admission did not cover identical full checkpoint roster')
    entries={}
    bucket_batches={str(m['ceiling']):(m['rows']+7)//8 for m in source['width_buckets']}
    for tag in sorted(roster):
        a=admit['checkpoints'][tag]
        canary=a['generated']
        require(canary['eight_modes_passed'] and canary['exact_legacy_diagonals_and_controls']
                and set(canary['branches'])==set(MODES[2:]) and a['generated_original_arithmetic_exact'] is True
                and all(b['dtype']=='torch.bfloat16' and all(v is True for k,v in b.items() if k!='dtype')
                        for b in canary['branches'].values()),'generated precision or E190 transplant canary failed')
        numerical(a['numeric_maxima'],lock)
        item=checked(path/f'private-{tag}.json',s['scalar_record_sha256'][tag])
        require(set(item)=={'checkpoint','adapter_sha256','held_wire_sha256','by_mode','blind','numeric_maxima',
                           'timing_by_width','model_load_seconds','peak'}
                and item['checkpoint']==tag and item['adapter_sha256']==models[tag]['adapter_sha256']
                and item['held_wire_sha256']==source['held_wire_sha256']
                and set(item['by_mode'])==set(MODES) and max(item['peak'].values())<=limits['allocator_cap_bytes']
                and {w:x['batches'] for w,x in item['timing_by_width'].items()}==bucket_batches,
                'checkpoint, wire shape or scalar retention rule changed')
        numerical(item['numeric_maxima'],lock)
        check_rows(item['blind'],shape,lock)
        entries[tag]=item
    return entries


def exact_parity(current,historic):
    require(set(current)==set(historic),'E190 parity checkpoint denominator differs')
    table={}
    for tag,item in current.items():
        require(set(item['by_mode'])==set(historic[tag])==set(MODES),'actual-control mode denominator differs')
        table[tag]={}
        for m in MODES:
            now=item['by_mode'][m]
            old=historic[tag][m]
            deltas=[]
            mismatch=wrong_greedy=0
            for a,b in zip(now,old,strict=True):
                require(set(a)==set(b) and all(a[k]==b[k] for k in ('id','target_tokens','context_tokens'))
                        and type(a['word_nll']) in (float,int) and isfinite(a['word_nll'])
                        and type(a['greedy_tokens']) is int and type(a['greedy_word']) is int
                        and a['greedy_word']==int(a['greedy_tokens']==a['target_tokens'])
                        and 0<=a['greedy_tokens']<=a['target_tokens'],
                        'historical parity input did not preserve exact score schema or target order')
                deltas.append(abs(a['word_nll']-b['word_nll']))
                mismatch+=a!=b
                wrong_greedy+=a['greedy_tokens']!=b['greedy_tokens']
            table[tag][m]={'rows':len(old),'mismatched_rows':mismatch,'greedy_count_mismatch':wrong_greedy,
                           'max_absolute_original_word_nll_delta':max(deltas)}
    return {'exact':all(y['mismatched_rows']==0 for x in table.values() for y in x.values()),'per_checkpoint_mode':table}


def orient(item,roles,lock):
    rows={r:[] for r in CENTER_ROLES}
    historical=item['by_mode']
    difference=0.
    for i,record in enumerate(item['blind']):
        marker=roles[str(i)]
        true_c=marker['target_center']
        target=marker['target_neighbors']
        sham=INV[target]
        anchor=sham*2
        for named,c in zip(CENTER_ROLES,(true_c,INV[true_c]),strict=True):
            scores=record['centers'][c][anchor]
            loss=lambda slot,content:historical[branch(c,slot+content)][i]['word_nll']
            old=loss(sham,target)+loss(target,sham)-loss(sham,sham)-loss(target,target)
            delta=abs(fsum(scores['actual'])-old)
            difference=max(difference,delta)
            require(delta<=4*record['target_tokens']*lock['float64_to_legacy_float32_nll_max_abs_error']+1e-12,
                    'oriented interaction disagrees with the exact historical matched arithmetic')
            rows[named].append(scores)
    return rows,difference


def absolute(rows,counts):
    nt=sum(counts)
    n=len(counts)
    report={}
    for center,x in rows.items():
        flat={m:[v for r in x for v in r[m]] for m in FIELDS}
        require(set(map(len,flat.values()))=={nt},'token denominator drift')
        token={k:fsum(flat[k])/nt for k in FIELDS if k!='residual_linf'}
        token['max_absolute_residual']=max(flat['residual_linf'])
        token['same_first_index_gold_argmax']=sum(new==old for new,old in zip(flat['actual_greedy_gold'],flat['additive_greedy_gold'],strict=True))/nt
        token['mean_absolute_residual']=fsum(map(abs,flat['residual']))/nt
        token['gold_gain']=sum(new and not old for new,old in zip(flat['actual_greedy_gold'],flat['additive_greedy_gold'],strict=True))/nt
        token['gold_loss']=sum(old and not new for new,old in zip(flat['actual_greedy_gold'],flat['additive_greedy_gold'],strict=True))/nt
        word={k:fsum(flat[k])/n for k in LOSS}
        word['average_within_word_token_rms']=fsum(fsum(r['residual_rms'])/len(r['residual_rms']) for r in x)/n
        word['any_step_leader_change']=sum(any(r['leader_changed']) for r in x)/n
        word['any_observed_top_tie']=sum(any(r['actual_top_tie']) for r in x)/n
        word['any_additive_top_tie']=sum(any(r['additive_top_tie']) for r in x)/n
        actual=[all(r['actual_greedy_gold']) for r in x]
        additive=[all(r['additive_greedy_gold']) for r in x]
        word['actual_greedy_exact']=sum(actual)/n
        word['additive_greedy_exact']=sum(additive)/n
        word['same_exact_word_argmax']=sum(a==b for a,b in zip(actual,additive,strict=True))/n
        word['all_steps_same_gold_margin_sign']=sum(all(r['same_gold_margin_sign']) for r in x)/n
        word['gold_gain']=sum(a and not b for a,b in zip(actual,additive,strict=True))/n
        word['gold_loss']=sum(b and not a for a,b in zip(actual,additive,strict=True))/n
        report[center]={'word':word,'token':token}
    return report


def statistics(vectors,counts,lock):
    tags=sorted(vectors)
    ar=np.stack([vectors[t] for t in tags])
    rng=np.random.default_rng(lock['conditional_bootstrap']['seed'])
    nd=lock['conditional_bootstrap']['draws']
    n=len(counts)
    pairs=np.asarray([[tags.index(f'{s}-lower_lr_kl05-{arm}') for arm in ('kam','dot')] for s in lock['seed_order']])
    draws=[]; matched=[]
    for start in range(0,nd,96):
        size=min(96,nd-start)
        ii=rng.integers(n,size=(size,n))
        ss=rng.integers(len(pairs),size=(size,len(pairs)))
        denom=counts[ii].sum(axis=1)
        collected=ar[:,ii].sum(axis=2).transpose(1,0,2,3)
        counts_and_word=np.stack([denom,np.full(size,n)],axis=-1)
        by_cl=collected[:, :, None] / counts_and_word[:,None,:,None,None]
        draws.append(by_cl)
        match=by_cl[np.arange(size)[:,None,None],pairs[ss]]
        matched.append((match[:,:,0]-match[:,:,1]).mean(axis=1))
    draws=np.concatenate(draws)
    matched=np.concatenate(matched)
    vals=ar.sum(axis=1)[:,None]/np.asarray([counts.sum(),n])[None,:,None,None]
    have=vals[pairs[:,0]]-vals[pairs[:,1]]
    matched_point=have.mean(axis=0)
    def format_intervals(x,y):
        percent=np.quantile(y,[.025,.975],axis=0)
        return {center:{unit:{name:{'point':float(x[u,c,j]),
                                     'conditional_95':[float(percent[0,u,c,j]),float(percent[1,u,c,j])]}
                              for j,name in enumerate(LOSS)} for u,unit in enumerate(('token','word'))}
                for c,center in enumerate(CENTER_ROLES)}
    untouched=tags.index(UNT)
    tolerance=lock['untouched_per_center_approximate_nll_tolerance_nats_per_token']
    level=lock['equivalence_conditional_interval_percent']/100
    p=(1-level)/2
    eq={}
    for c,center in enumerate(CENTER_ROLES):
        bounds=np.quantile(draws[:,untouched,0,c,2:],[p,1-p],axis=0)
        signed_lo,signed_hi=bounds[:,0]
        abs_lo,abs_hi=bounds[:,1]
        eq[center]={'signed_90':list(map(float,(signed_lo,signed_hi))),
                    'mean_absolute_90':list(map(float,(abs_lo,abs_hi))),
                    'signed_point':float(vals[untouched,0,c,2]),
                    'mean_absolute_point':float(vals[untouched,0,c,3]),
                    'practical_bound':tolerance,
                    'approximate_mean_nll_sufficiency_on_frozen_panel':bool(
                        -tolerance<=signed_lo<=signed_hi<=tolerance and abs_hi<=tolerance)}
    return {'untouched_practical_residual_nll_check_by_center':eq,
            'checkpoint_interaction_intervals':{t:format_intervals(vals[i],draws[:,i]) for i,t in enumerate(tags)},
            'matched_kam_minus_dot_interaction_intervals':format_intervals(matched_point,matched),
            'matched_seed_order':lock['seed_order'],'matched_per_seed_token_then_word_true_then_sham_actual_norm_residual':have[:,:,:,:3].tolist()}


def grade(args,out):
    cfg,lock,source,_,models=locked()
    previous,shape=e190_records(args.historical_run,lock['historical_e190_score_seal_sha256'],cfg,source,models)
    require(sum(t for _,t in shape)==source['target_tokens']
            and Counter(str(t) for _,t in shape)==Counter(source['target_token_histogram']),
            'historical target-count baseline differs')
    current=authenticate(args.run,args.seal,cfg,lock,source,models,shape)
    parity=exact_parity(current,previous)
    base={'study':lock['study'],'historical_e190_score_seal_sha256':lock['historical_e190_score_seal_sha256'],
          'score_seal_sha256':args.seal,'rows':source['rows'],'target_tokens':source['target_tokens'],
          'original_e190_all_arm_exact_parity':parity,'confirmatory_generalization':False,
          'aggregate_only':True,'vectors_or_raw_records_exported':False}
    if not parity['exact']:
        print('E200 original parity stop',write(out,{**base,'status':'stop-original-parity','roles_opened':False},sync=True))
        raise SystemExit(2)
    roles=checked(args.roles,source['group_map_sha256'])
    sort_roles(roles,source)
    reports={}
    arrays={}
    deltas={}
    counts=[t for _,t in shape]
    for tag,item in current.items():
        oriented,difference=orient(item,roles,lock)
        reports[tag]=absolute(oriented,counts)
        deltas[tag]=difference
        def step_sums(row):
            return [*[fsum(row[k]) for k in LOSS],fsum(map(abs,row['residual']))]
        arrays[tag]=np.asarray([[step_sums(oriented[c][i]) for c in CENTER_ROLES] for i in range(len(counts))])
    report={**base,'status':'descriptive-complete','roles_opened_only_after_both_seals_and_exact_parity':True,
            'source_oriented_counterfactual_anchor':'sham content and sham location, selected after exact parity',
            'terms':'actual, softmax normalization, residual contribution to exact gold NLL',
            'seed_and_group_conditional_bootstrap':lock['conditional_bootstrap'],
            'maximum_per_checkpoint_e190_original_oriented_interaction_float_difference':deltas,
            'by_checkpoint':reports,
            **statistics(arrays,np.asarray(counts),lock)}
    print('E200 descriptive aggregate',write(out,report,sync=True))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for name in ('historical-run','run','roles','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seal',required=True)
    args=p.parse_args()
    grade(args,args.output)
