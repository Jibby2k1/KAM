"""Grade sealed E252 runs in physically separate CPU source custody."""
from argparse import ArgumentParser
from math import isfinite,log
from pathlib import Path

import numpy as np

from common import key
from official_metric import decide,reduce
from roles import KEY,alock
from serve_e252 import auth_role,checkpoints,wire_exact
from transport import require,record,verified


def finite(v):
    return type(v) in (int,float) and isfinite(v)


def auth_terminal(path,pin,tag,lock,src,cfg,models,wire,a):
    k={'study':lock['study'],'tag':tag,'role':a.role,'source_safe_sha256':lock['source_safe_sha256'],
       'reader_lock_sha256':a.lock_sha256,'role_receipt_sha256':a.role_sha256,'dev_decision_sha256':a.dev_sha256}
    t=verified(path,pin)
    require({q:t[q] for q in k}==k and t['status']=='sealed-complete' and t['labels_consumed'] is False and
            t['native_wire_opened_after_generated_gate'] is True and 0<t['wall_s']<=lock['gpu_limits']['application_s'],
            'Score receipt is incomplete, unmatched or failed custody')
    d=verified(path.parent/'admission.json',t['admission_sha256'])
    require({q:d[q] for q in k}==k and d['admitted'] is True and d['native_wire_opened'] is False and
            d['runtime']==cfg['runtime'] and 0<d['projected_all_in_s']<=lock['gpu_limits']['projection_cap_s'] and
            0<max(d['peak'].values())<=lock['gpu_limits']['peak_bytes'],
            'Missing or wrong initial generated runtime admission')
    for row in src['shapes']:
        child=d['widths'][str(row['width'])]
        require(all(child[q]==x for q,x in row.items()) and child['same_shape_repeat_exact'] is True and
            child['permutation_exact'] is True and len(child['repeat_times_s'])==lock['gpu_limits']['warm_repeats'] and
            all(finite(x) and x>0 for x in child['repeat_times_s']) and
            max(child['repeat_times_s'])==child['worst_repeated_s'] and
            all(child['numeric_canary'][x] is True for x in ('same_question_gather_vs_dense_choice_and_ties',
                'same_question_stock_vs_explicit_choice_and_ties','future_token_isolation_bits_exact',
                'visible_token_change_positive','left_padding_and_score_position_exact')),
            'Missing exact B8 width or numerical canary')
    s=verified(path.parent/'private-four-choice-scores.json',t['private_score_sha256'])
    require({q:s[q] for q in k}==k and s['status']=='complete-role-score-distributions' and s['labels_consumed'] is False and
        s['runtime']==d['runtime'] and s['model_adapter_sha256']==models[tag]['adapter_sha256'] and
        s['admission_sha256']==t['admission_sha256'] and s['role_wire_sha256']==src['wire_sha256'] and
        s['source_order_sha256']==src['source_order_sha256'] and
        0<max(s['peak'].values())<=lock['gpu_limits']['peak_bytes'],
        'Score body adapter, wire or backend was not the exact sealed assignment')
    items=s['rows']
    require(len(items)==len(wire)==src['role_rows'] and all(x['code']==r['code'] and x['display_labels']==r['display_labels'] and
          len(x['label_logits'])==4 and all(finite(v) for v in x['label_logits'])
          for r,x in zip(wire,items)), 'Source order, exact 500 rows or finite distribution changed')
    shape_times=s['native_synchronized_timing']
    require(set(shape_times)=={str(x['width']) for x in src['shapes']},'Missing actual physical width')
    for row in src['shapes']:
        times=shape_times[str(row['width'])]
        require(times['batches']==len(times['batch_s'])==row['b8_batches'] and times['input_rows']==row['rows'] and
              times['first_batch_bitwise_repeats']==lock['gpu_limits']['native_repeats_per_width'] and
              all(finite(v) and v>0 for v in times['batch_s']),'Native GPU B8 count or exact repeat differs')
    return items,s['peak'],{w:{'native_batches':d['batches'],'native_rows':d['input_rows'],
          'p50_s':float(np.median(d['batch_s'])),'max_s':max(d['batch_s']),'total_s':sum(d['batch_s'])}
         for w,d in shape_times.items()}


def paired(rows,truth,groups,lock,cfg):
    seeds=(731201,731211,731221)
    shape_order=sorted(set(groups))
    group_index={k:i for i,k in enumerate(shape_order)}
    group_id=np.asarray([group_index[g] for g in groups])
    row_count=np.bincount(group_id)
    options={}
    for a in cfg['checkpoints']:
        tag=key(a)
        v=[]
        for row,t in zip(rows[tag],truth,strict=True):
            label,nll,_=decide(row['display_labels'],row['label_logits'],t['correct_display_label'])
            v.append((float(label==t['correct_display_label']),nll))
        options[tag]=np.asarray(v)
    differences=np.stack([options[key((s,'lower_lr_kl05','kam'))]-options[key((s,'lower_lr_kl05','dot'))] for s in seeds])
    mean=differences.mean(0)
    collapses=np.stack([np.bincount(group_id,weights=mean[:,i]) for i in range(2)],axis=1)
    b=lock['bootstrap']
    rng=np.random.default_rng(b['seed'])
    draws=rng.integers(0,len(shape_order),size=(b['draws'],len(shape_order)))
    sampled=collapses[draws].sum(1)/row_count[draws].sum(1)[:,None]
    quant=np.quantile(sampled,[.025,.975],axis=0)
    labels=('accuracy_fraction','four_way_label_nll_nats')
    return {'held_component_bootstrap':b,'estimand':'matched KAM minus dot, complete row-weighted average, fixed checkpoints',
            'independent_component_count':len(shape_order),'signs_helpful':{'accuracy_fraction':'positive','four_way_label_nll_nats':'negative'},
            'fixed_seed_mean':dict(zip(labels,map(float,mean.mean(0)))),
            'by_seed':{str(k):dict(zip(labels,map(float,r))) for k,r in zip(seeds,differences.mean(1))},
            'component_bootstrap95':dict(zip(labels,quant.T.tolist()))}


def main(a):
    lock,m,spec=alock(a.lock_sha256)
    src=auth_role(a,lock,m)
    cfg,models=checkpoints(lock)
    wire,_=wire_exact(a.wire,src,lock)
    tags=[key(r) for r in (cfg['checkpoints'] if a.role=='held' else cfg['checkpoints'][:1])]
    require(len(a.terminal)==len(tags),'Incomplete ordered frozen checkpoint terminal roster')
    observations={}
    telemetry={}
    for tag,(p,pin) in zip(tags,a.terminal,strict=True):
        one,peak,time=auth_terminal(Path(p),pin,tag,lock,src,cfg,models,wire,a)
        observations[tag]=one
        telemetry[tag]={'peak':peak,'native':time}
    pin=m['source_roles'][KEY[a.role]]['private_truth_sha256']
    truth=verified(a.truth,pin) # The only label open follows the complete exact model/source audit.
    labels=truth['rows']; n=lock['expected_rows'][a.role]
    require(truth['study']==lock['study'] and truth['role']==a.role and len(labels)==n and
        len({x['official_id'] for x in labels})==n and [x['code'] for x in labels]==[x['code'] for x in wire] and
        len({x['source_component'] for x in labels})==lock['expected_components'][a.role],
        'Wrong signed publisher answer role, unique denominator or connected components')
    all_points={tag:reduce(wire,observations[tag],labels,n) for tag in tags}
    out={'study':lock['study'],'source_safe_sha256':lock['source_safe_sha256'],'reader_lock_sha256':a.lock_sha256,
         'role_receipt_sha256':a.role_sha256,'closed_role':a.role,'score_seals_authenticated_before_truth':True,
         'ordered_terminal_sha256':[pin for _,pin in a.terminal],'per_question_scores_or_labels_written':False,
         'ordinary_publisher_one_letter_accuracy':True,'native_b8_resource_by_checkpoint':telemetry}
    if a.role=='development':
        row=all_points[tags[0]]
        passed=row['accuracy']>=lock['dev_gate']['minimum_accuracy'] and row['mean_four_way_label_nll_nats']<log(4)
        out.update(status='untouched-development-competence-pass' if passed else 'untouched-development-competence-stop',
            **{'pass':passed},aggregate=row,nominated_model=tags[0],no_held_truth_opened=True)
    else:
        canary=sum(x['correct_display_label']=='A' for x in labels)/n
        require(canary==spec['official_scorer']['dummy_all_A_accuracy'] and n==500,
                'Independent original publisher all-A prediction integrity failed')
        out.update(status='all-seven-full-500-benchmark-aggregates-complete',official_denominator=500,
            all_a_check_against_scorer=canary,model_order=tags,absolute_test_by_checkpoint=all_points,
            paired=paired(observations,labels,[x['source_component'] for x in labels],lock,cfg))
    print(record(a.out,out))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--role',choices=KEY,required=True)
    for k in ('role-receipt','wire','truth','out'):
        p.add_argument('--'+k,type=Path,required=True)
    for k in ('lock-sha256','role-sha256'):
        p.add_argument('--'+k,required=True)
    p.add_argument('--terminal',nargs=2,action='append',required=True,metavar=('TERMINAL','SHA256'))
    p.add_argument('--dev-decision',type=Path); p.add_argument('--dev-sha256')
    main(p.parse_args())
