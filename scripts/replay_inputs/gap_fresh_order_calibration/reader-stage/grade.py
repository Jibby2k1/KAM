"""Grade sealed distinguishable GAP dev/held views and decide untouched competence."""
from argparse import ArgumentParser
from math import isfinite
from pathlib import Path

import numpy as np

from common import HERE, checked, digest, key, plan, read, require, write

UNT='0-untouched-pretrained'
SEEDS=(731201,731211,731221)
PATHS=('full','anchor-window')


def choice(margin): return 'A' if margin>0 else 'B' if margin<0 else None


def aligned(records,n):
    require([(r['id'],r['view']) for r in records]==[(i,j) for i in range(n) for j in (0,1)],'mirror score roster differs')
    out=np.empty((n,2),dtype=float)
    for r in records:
        z=r['label_logits'];require(len(z)==2 and all(isfinite(x) for x in z),'nonfinite candidate logit')
        out[r['id'],r['view']]=(z[0]-z[1])*(1 if r['view']==0 else -1)
    return out


def positive_pairs(predictions,truth):
    total=len(truth);require(len(predictions)==total and total>0,'wrong metric denominator')
    correct=sum(p==g for p,g in zip(predictions,truth,strict=True))
    attempted=sum(p is not None for p in predictions)
    false_pos=attempted-correct;false_neg=total-correct
    return {'rows':total,'correct':correct,'exact_accuracy':correct/total,'positive_tp':correct,'positive_fp':false_pos,
            'positive_fn':false_neg,'precision':correct/attempted if attempted else 0.,'recall':correct/total,
            'f1':2*correct/(attempted+total),'coverage':attempted/total,'ties':total-attempted}


def evaluate(margins,truth):
    result={}
    for name,vector in (('forward',margins[:,0]),('mirror',margins[:,1]),('pooled',margins.mean(axis=1))):
        z=[choice(x) for x in vector]; out=positive_pairs(z,truth)
        err=np.logaddexp(0.,-vector*np.asarray([1 if y=='A' else -1 for y in truth]))
        out['binary_nll']=float(err.mean());result[name]=out
    correct=sum(choice(a)==y and choice(b)==y for (a,b),y in zip(margins,truth,strict=True))
    result['complete_both_exact']={'rows':len(truth),'correct':correct,'exact_accuracy':correct/len(truth)}
    return result


def point_vectors(margins,truth):
    vector=margins.mean(axis=1); orient=np.asarray([1 if y=='A' else -1 for y in truth]); signed=orient*vector
    return np.stack((signed>0,np.logaddexp(0.,-signed)),axis=1)


def bootstrap(diff,cfg):
    if len(diff.shape)==2: diff=diff[None,:,:]
    m,n,k=diff.shape;gen=np.random.default_rng(cfg['bootstrap']['seed']); count=cfg['bootstrap']['draws']
    values=[]
    for i in range(0,count,256):
        batch=min(count-i,256); relevant=gen.integers(n,size=(batch,n)); fit=gen.integers(m,size=(batch,m))
        values.append(diff[fit[:,:,None],relevant[:,None,:]].mean(axis=(1,2)))
    draws=np.concatenate(values); seeds=diff.mean(axis=1); average=seeds.mean(axis=0)
    return [{'effect':float(avg),'ci95':np.quantile(draws[:,j],[.025,.975]).tolist(),
             'per_seed_point':seeds[:,j].tolist()} for j,avg in enumerate(average)]


def authenticated_scores(args,cfg):
    src=checked(args.source,args.source_sha);term=read(args.run/'terminal.json')
    require(src['study']==cfg['study'] and src['role']==args.role and src['rows']==cfg['source_roles'][args.role]
            and term['status']=='sealed-complete' and term['role']==args.role and term['score_seal_sha256']==args.seal,
            'role or completed score seal differs')
    s=checked(args.run/'score-seal.json',args.seal)
    require(s['study']==cfg['study'] and s['role']==args.role and s['plan_sha256']==digest(HERE/'plan.json')
            and s['protocol_sha256']==digest(HERE/'PROTOCOL.md') and s['source_receipt_sha256']==args.source_sha
            and s['runtime']==cfg['runtime'] and s['model_scoring_complete'] and s['role_wire_opened_after_generated_admission']
            and not s['labels_consumed_by_runner'],'sealed scores did not adhere to role protocol')
    generated=checked(args.run/'generated-admission.json',s['admission_sha256'])
    req=[key(x) for x in (cfg['checkpoints'][:1] if args.role=='dev' else cfg['checkpoints'])]
    require(generated['go'] and not generated['role_wire_opened'] and generated['role']==args.role
            and set(req)==set(s['scores'])==set(generated['checkpoints']), 'checkpoint preflight roster differs')
    for x in generated['checkpoints'].values():
        fixture=x['canary']; require(all(fixture[name] for name in ('scalar_truth_table_exact','full_stock_choice_tie_exact',
            'masked_id_bitwise_invariant','unmasked_positive','future_causal_bitwise_invariant')),'generated causal preflight failed')
    pins=read(HERE/'checkpoints.json')['models']; output={}
    for tag in req:
        scores=checked(args.run/f'private-{tag}.json',s['scores'][tag])
        require(set(scores['by_mode'])==set(PATHS) and scores['tag']==tag and scores['role']==args.role
                and scores['adapter_sha256']==pins[tag]['adapter_sha256'] and scores['role_wire_sha256']==src['wire_sha256'], 'raw score provenance changed')
        output[tag]={path:aligned(rows,src['rows']) for path,rows in scores['by_mode'].items()}
    return src,output


def full_grade(args):
    cfg=plan(); source,locked=authenticated_scores(args,cfg)
    # This is the first access to the role's protected labels, after the full score seal.
    private=checked(args.gold,source['scorer_sha256'])
    rows=private['rows']; n=source['rows']
    require(private['study']==cfg['study'] and private['role']==args.role and [x['id'] for x in rows]==list(range(n)) and all(
        row['winner'] in ('A','B') and row['nearest'] in ('A','B') and row['pronoun_stratum'] in ('masculine','feminine')
        and type(row['scope_active']) is bool for row in rows),'scorer source diverges')
    require(sum(r['scope_active'] for r in rows)==source['context_control_active_cases'],'context activation count differs')
    truth=np.asarray([r['winner'] for r in rows]); nearest=np.asarray([r['nearest'] for r in rows]); nr=nearest==truth
    memberships={'all':np.arange(n),'masculine':np.flatnonzero([r['pronoun_stratum']=='masculine' for r in rows]),
                 'feminine':np.flatnonzero([r['pronoun_stratum']=='feminine' for r in rows]),
                 'context_control_active':np.flatnonzero([r['scope_active'] for r in rows])}
    memberships={k:i for k,i in memberships.items() if len(i)}
    baselines={k:positive_pairs(nearest[i],truth[i]) for k,i in memberships.items()}
    reports={tag:{mode:{g:evaluate(mat[i],truth[i]) for g,i in memberships.items()} for mode,mat in by.items()} for tag,by in locked.items()}
    binary={tag:{path:point_vectors(mat,truth) for path,mat in by.items()} for tag,by in locked.items()}
    base_matrix=binary[UNT]['full']; criteria={'minimum_accuracy':cfg['gate']['minimum_untouched_full_pooled_dev_accuracy']}
    pooled=float(base_matrix[:,0].mean()); near=float(nr.mean()); margin=bootstrap((base_matrix[:,0]-nr)[:,None],cfg)[0]
    result={'study':cfg['study'],'role':args.role,'rows':n,'score_complete':True,'score_seal_sha256':args.seal,
            'source_receipt_sha256':args.source_sha,'plan_sha256':digest(HERE/'plan.json'),'protocol_sha256':digest(HERE/'PROTOCOL.md'),
            'source_scope':'annotated candidate and pronoun markers, distinct from native GAP mention extraction',
            'by_checkpoint_context_and_strata':reports,'closest_mention_baseline_by_stratum':baselines,
            'untouched_full_minus_nearest_exact':margin,
            'untouched_full_minus_fixed_window':dict(zip(('pooled_exact','binary_nll'),bootstrap(base_matrix-binary[UNT]['anchor-window'],cfg),strict=True)),
            'untouched_active_context_rows':len(memberships.get('context_control_active',[])),
            'two_view_pool':'mean raw label A−B margins after mirroring sign; exact ties abstain','aggregate_only':True}
    if args.role=='dev':
        hit=pooled>=criteria['minimum_accuracy'];over=margin['effect']>0
        result['competence']={'passed':hit and over,'explicit_minimum_pooled_passed':hit,'positive_margin_gate_passed':over,
            'point_full_pooled_exact':pooled,'point_nearest':near,'point_margin_over_nearest':margin['effect']}
    else:
        result['dev_decision_sha256']=source['dev_decision_sha256']
        matched={p:np.stack([binary[f'{seed}-lower_lr_kl05-kam'][p]-binary[f'{seed}-lower_lr_kl05-dot'][p] for seed in SEEDS]) for p in PATHS}
        result['kam_minus_dot_descriptive']={p:dict(zip(('pooled_exact','binary_nll'),bootstrap(d,cfg),strict=True)) for p,d in matched.items()}
        result['kam_minus_dot_full_window_interaction_descriptive']=dict(zip(('pooled_exact','binary_nll'),bootstrap(matched['full']-matched['anchor-window'],cfg),strict=True))
    print('GAP aggregate scorer receipt',write(args.output,result,sync=True),args.role)


def fixture():
    records=[{'id':0,'view':0,'label_logits':[2,0]},{'id':0,'view':1,'label_logits':[1,3]},
             {'id':1,'view':0,'label_logits':[1,2]},{'id':1,'view':1,'label_logits':[2,1]},
             {'id':2,'view':0,'label_logits':[0,0]},{'id':2,'view':1,'label_logits':[0,0]}]
    a=aligned(records,3)
    grade=evaluate(a,['A','B','A'])
    require(np.array_equal(a,np.array([[2,2],[-1,-1],[0,0]])) and grade['pooled']['correct']==2
            and grade['pooled']['precision']==1 and grade['pooled']['recall']==2/3 and grade['pooled']['f1']==4/5
            and grade['complete_both_exact']['correct']==2,'two-view sign or exactly-one tie policy differs')
    return True


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__); parser.add_argument('--role',choices=('dev','held'),required=True)
    for name in ('run','source','gold','output'): parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--source-sha',required=True); parser.add_argument('--seal',required=True)
    fixture(); full_grade(parser.parse_args())
