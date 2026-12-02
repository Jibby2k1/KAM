"""Authenticate all E197 score files before opening one role's scorer map."""
from argparse import ArgumentParser
from collections import Counter
from math import exp, fsum, isfinite, log
from pathlib import Path

from common import HERE, checked, digest, key, plan, read, require, write
from prepare_source import BASELINES, STRATA, verify_dev_gate
from reader import roster, source_receipt


def choice(scores):
    top=max(scores.values())
    winners=[k for k,v in scores.items() if v==top]
    return winners[0] if len(winners)==1 else None


def nll(values,correct):
    maximum=max(values)
    return maximum+log(fsum(exp(x-maximum) for x in values))-values[correct]


def alignment(raw,order):
    require(len(raw)==len(order)==4 and set(order)==set(range(4)),'incomplete or repeated answer slots')
    out=[0.]*4
    for k,z in zip(order,raw,strict=True):
        out[k]=z
    return out


def marginals(logits,value_groups):
    m=max(logits)
    scores=[exp(z-m) for z in logits]
    edition={j:fsum(scores[2*j:2*j+2]) for j in (0,1)}
    values={g:fsum(s for i,s in enumerate(scores) if value_groups[i]==g) for g in sorted(set(value_groups))}
    return choice(edition),choice(values)


def trial(aligned,truth,groups):
    joint=choice(dict(enumerate(aligned)))
    ed,value=marginals(aligned,groups)
    right_e=truth//2
    right_v=groups[truth]
    return {'joint':joint==truth,'edition':ed==right_e,'value':value==right_v,
            'joint_projected_edition':joint is not None and joint//2==right_e,
            'joint_projected_value':joint is not None and groups[joint]==right_v,
            'joint_tie':joint is None,'edition_tie':ed is None,'value_tie':value is None,
            'nll':nll(aligned,truth)}


def per_case(raw,gold):
    both=[]
    groups=gold['value_groups']
    for cut,side in enumerate(gold['cutoffs']):
        truth=side['truth']
        order=side['slot_to_cell']
        v1,v2=(alignment(raw[cut][i],o) for i,o in enumerate(order))
        pooled=[(x+y)/2 for x,y in zip(v1,v2,strict=True)]
        both.append({'forward':trial(v1,truth,groups),'mirror':trial(v2,truth,groups),
                     'pooled':trial(pooled,truth,groups)})
    return both


def mean(rows):
    return fsum(rows)/len(rows)


def tally(result):
    return {'n':len(result),**{k:sum(r[k] for r in result) for k in result[0] if k!='nll'},
            'mean_nll':mean([r['nll'] for r in result])}


def components(both):
    return {'complete_joint':all(side[view]['joint'] for side in both for view in ('forward','mirror')),
            **{f'pooled_{k}':mean([side['pooled'][k] for side in both]) for k in ('joint','edition','value','nll')}}


def aggregations(rows,idx):
    subset=[rows[i] for i in idx]
    return {'components':len(subset),'complete_joint':sum(components(x)['complete_joint'] for x in subset),
            'times':{part:{view:tally([row[q][view] for row in subset for q in offsets])
                           for view in ('forward','mirror','pooled')}
                     for part,offsets in (('both',(0,1)),('before',(0,)),('after',(1,)))}}


def compare(a,b):
    diffs=[{k:float(x[k])-float(y[k]) for k in x}
           for x,y in zip(map(components,a),map(components,b),strict=True)]
    return diffs


def descriptive(matrices,parents,indices):
    keys=tuple(matrices[0][indices[0]])
    removed=sorted({parents[i] for i in indices})
    def average(k,include):
        return [mean([matched[i][k] for i in include]) for matched in matrices]
    out={}
    for k in keys:
        per_seed=average(k,indices)
        omit=[mean(average(k,[i for i in indices if parents[i]!=p])) for p in removed]
        out[k]={'seed_mean':mean(per_seed),'by_seed':per_seed,'target_parent_omission_minmax':[min(omit),max(omit)]}
    return out


def controls(rows,idx):
    out={}
    for control in BASELINES:
        by_case=[]
        for i in idx:
            row=rows[i]
            hits=[]
            for cut in row['cutoffs']:
                truth=cut['truth']
                candidate=cut['baselines'][control]
                val=row['value_groups']
                hits.append({'joint':candidate==truth,'edition':candidate//2==truth//2,
                             'value':val[candidate]==val[truth]})
            by_case.append(hits)
        out[control]={'components':len(by_case),'complete_joint':sum(all(x['joint'] for x in both) for both in by_case),
                      'pooled_n':2*len(by_case),'pooled_correct':{k:sum(x[k] for both in by_case for x in both)
                      for k in ('joint','edition','value')}}
    return out


def valid_gold(gold,src):
    rows=gold['rows']
    require(set(gold)=={'study','role','rows'} and gold['study']==src['study'] and gold['role']==src['role']
            and [r['id'] for r in rows]==list(range(src['rows']))
            and Counter(r['stratum'] for r in rows)=={stratum:48 for stratum in STRATA},
            'wrong private scorer roster')
    for r in rows:
        value=r['value_groups']
        require(set(r)=={'id','stratum','parent','value_groups','cutoffs'} and len(r['cutoffs'])==2
                and len(value)==4 and all(type(x) is int and 0<=x<4 for x in value)
                and {value[0],value[2]}.isdisjoint({value[1],value[3]})
                and (value[0]==value[2])==(r['stratum']=='mature_unchanged')
                and len(r['parent'])==3 and r['parent'].isdigit(),
                'source scorability or numeric grouping differs')
        before,after=r['cutoffs']
        require(before['slot_to_cell']==after['slot_to_cell']
                and len(before['slot_to_cell'])==2 and set(before['slot_to_cell'][0])==set(range(4))
                and len(before['slot_to_cell'][0])==4 and before['slot_to_cell'][1]==list(reversed(before['slot_to_cell'][0])),
                'choice mirrors or cross-cutoff label alignment differs')
        for expected,cut in zip((0,2),(before,after),strict=True):
            require(cut['truth']==expected and cut['baselines']=={'earliest':0,'latest':2,'typed_oracle':expected,
                    'valid_time_only':cut['baselines']['valid_time_only']}
                    and cut['baselines']['valid_time_only'] in (0,2)
                    and before['baselines']['valid_time_only']==after['baselines']['valid_time_only'],
                    'edition oracle or cutoff-blind baseline changed')
    return rows


def committed_scores(args,cfg,src):
    term=read(args.run/'terminal.json')
    require(term=={'role':args.role,'score_seal_sha256':args.seal,'status':'sealed-complete'},
            'role score stage has no matching complete terminal receipt')
    s=checked(args.run/'score-seal.json',args.seal)
    require(s['study']==cfg['study'] and s['role']==args.role and s['plan_sha256']==digest(HERE/'plan.json')
            and s['protocol_sha256']==digest(HERE/'PROTOCOL.md') and s['source_receipt_sha256']==args.source_sha
            and s['model_scoring_complete'] is True and s['role_wire_opened_after_generated_admission'] is True
            and s['labels_consumed_by_runner'] is False and s['runtime']==cfg['runtime']
            and s['dev_decision_sha256']==src['dev_decision_sha256'],
            'role scoring seal is incompatible')
    limits=cfg['timing']
    admission=checked(args.run/'generated-admission.json',s['admission_sha256'])
    assignments=cfg['checkpoints'] if args.role=='held' else cfg['checkpoints'][:1]
    tags={key(a) for a in assignments}
    require(admission['study']==cfg['study'] and admission['role']==args.role and admission['go'] is True
            and admission['role_wire_opened'] is False and admission['source_receipt_sha256']==args.source_sha
            and 0<admission['projected_all_in_seconds']<=limits['max_projected_s']
            and 0<admission['peak_bytes']<=limits['allocator_cap_bytes']
            and set(admission['checkpoints'])==set(s['scores'])==set(s['observed_timings'])==tags
            and 0<s['scoring_wall_seconds']<=limits['application_s'],
            'generated gate or checkpoint roster did not verify')
    pins=checked(HERE/'checkpoints.json',cfg['model']['checkpoint_roster_sha256'])['models']
    data={}
    for tag in sorted(tags):
        item=checked(args.run/f'private-{tag}.json',s['scores'][tag])
        rows=item['scores']
        require(item['study']==cfg['study'] and item['role']==src['role'] and item['checkpoint']==tag
                and item['wire_sha256']==src['wire_sha256'] and item['source_receipt_sha256']==args.source_sha
                and item['adapter_sha256']==pins[tag]['adapter_sha256']
                and [(r['id'],r['cutoff'],r['mirror']) for r in rows]==roster(src['rows']),
                'score role digest, frozen adapter or view roster differs')
        for r in rows:
            z=r['label_logits']
            require(set(r)=={'id','cutoff','mirror','label_logits'} and len(z)==4
                    and all(type(x) in (int,float) and isfinite(x) for x in z),'unexpected or nonfinite raw choice logits')
        data[tag]=[[[rows[4*i+2*q+v]['label_logits'] for v in range(2)] for q in range(2)]
                   for i in range(src['rows'])]
    return s,data


def grade(args):
    cfg=plan()
    src=source_receipt(args.source,args.source_sha,args.role,cfg)
    if args.role=='held':
        verify_dev_gate(args.dev_decision,args.dev_sha,cfg)
        require(src['dev_decision_sha256']==args.dev_sha,'held grade decision does not match staged source')
    else:
        require(args.dev_decision is None and args.dev_sha is None and src['dev_decision_sha256'] is None,
                'development receives no held decision')
    seal,raw=committed_scores(args,cfg,src)
    gold=valid_gold(checked(args.gold,src['scorer_sha256']),src)
    base=key(cfg['checkpoints'][0])
    folds={'all':list(range(len(gold))),**{s:[i for i,r in enumerate(gold) if r['stratum']==s] for s in STRATA}}
    cases={tag:[per_case(z,g) for z,g in zip(raws,gold,strict=True)] for tag,raws in raw.items()}
    reports={tag:{s:aggregations(xs,idx) for s,idx in folds.items()} for tag,xs in cases.items()}
    baselines={s:controls(gold,idx) for s,idx in folds.items()}
    for stratum,d in baselines.items():
        for name,stats in d.items():
            exact=name=='typed_oracle'
            require(stats['complete_joint']==(stats['components'] if exact else 0)
                    and stats['pooled_correct']['joint']/(stats['pooled_n'])==(1. if exact else .5),
                    'deterministic baseline falsified the registered geometry')
    result={'study':cfg['study'],'role':args.role,'rows':src['rows'],'score_seal_sha256':args.seal,
            'plan_sha256':digest(HERE/'plan.json'),'protocol_sha256':digest(HERE/'PROTOCOL.md'),
            'source_corpus_commitment_sha256':cfg['source_corpus_commitment_sha256'],
            'source_receipt_sha256':args.source_sha,'score_complete':True,'aggregate_only':True,
            'by_checkpoint':reports,'deterministic_controls':baselines,
            'timing_scope':seal['timing_scope'],'scoring_wall_seconds':seal['scoring_wall_seconds'],
            'observed_timing':seal['observed_timings']}
    passed=True
    if args.role=='dev':
        model=reports[base]['all']
        vals=model['times']['both']['pooled']
        point={'complete_joint':model['complete_joint']/src['rows'],
               **{f'pooled_{k}':vals[k]/vals['n'] for k in ('joint','edition','value')}}
        refs={name:r['pooled_correct']['joint']/r['pooled_n']
              for name,r in baselines['all'].items() if name!='typed_oracle'}
        criteria={name:v>=cfg['gate'][f'min_{name}'] for name,v in point.items()}
        criteria['above_all_cutoff_blind']=all(point['pooled_joint']>p for p in refs.values())
        passed=all(criteria.values())
        result['competence']={'passed':passed,'checks':criteria,'untouched':point,
                               'cutoff_blind_baseline_pooled_joint':refs}
    else:
        seeds=sorted({a[0] for a in cfg['checkpoints'] if a[-1]!='pretrained'})
        matched=[compare(cases[key((seed,'lower_lr_kl05','kam'))],cases[key((seed,'lower_lr_kl05','dot'))])
                 for seed in seeds]
        parents=[r['parent'] for r in gold]
        result['matched_kam_minus_dot_fixed_roster_descriptive']={s:descriptive(matched,parents,idx) for s,idx in folds.items()}
        result['matched_seed_order']=seeds
        result['dev_decision_sha256']=args.dev_sha
    print('E197 aggregate scorer receipt',args.role,write(args.output,result,sync=True),
          'competence-pass' if args.role=='dev' and passed else 'competence-stop' if args.role=='dev' else 'held-complete')
    if not passed:
        raise SystemExit(2)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--role',choices=('dev','held'),required=True)
    for name in ('run','source','gold','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--source-sha',required=True)
    p.add_argument('--seal',required=True)
    p.add_argument('--dev-decision',type=Path)
    p.add_argument('--dev-sha')
    grade(p.parse_args())
