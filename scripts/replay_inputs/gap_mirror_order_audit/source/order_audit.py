"""Held-only E204 readback of GAP order robustness. Output contains counts only."""
from argparse import ArgumentParser
from math import isfinite
from pathlib import Path
from struct import pack, unpack
from types import SimpleNamespace

import numpy as np

from common import HERE, checked, digest, key, plan, read, require, write
from grade import UNT, SEEDS, PATHS, authenticated_scores, evaluate, fixture as original_fixture
from prepare_source import verify_dev_gate

BASE_EVENTS=('complete_both','pooled_correct','pooled_wrong','pooled_tie','adequate_one_wrong',
             'adequate_one_tie','order_loss_among_all')
METRICS=(*BASE_EVENTS,'negative_order_loss_contribution','robust_given_pooled_correct')


def edition_lock():
    lock=read(HERE/'ORDER_AUDIT_LOCK.json')
    cfg=plan()
    pins=lock['e191_pins']
    local=checked(HERE/'generated-cpu-qualification.json',pins['original_generated_cpu_fixture_sha256'])
    require(cfg['study']==lock['base_study'] and cfg['source_roles']['held']==lock['held_rows']==384
            and tuple(lock['paths'])==PATHS and tuple(lock['seed_order'])==SEEDS and lock['views']==2
            and digest(HERE/'checkpoints.json')==cfg['model']['checkpoint_roster_sha256'],
            'frozen original geometry, source count or checkpoint roster did not verify')
    require(local['independent_grade_orientation_and_ties'] and local['failed_dev_cannot_authorize_held']
            and local['generated_sdpa_mask_and_future_exact'] and local['scalar_causal_geometry']
            and not local['native_held_opened'] and original_fixture(),'original E191 grading fixture failed')
    return cfg,lock


def bf16_scalar(value):
    if type(value) not in (float,int) or not isfinite(value):
        return False
    try:
        raw=pack('>f',float(value))
    except OverflowError:
        return False
    return raw[2:]==b'\x00\x00' and unpack('>f',raw)[0]==value


def raw_position_margins(records,n):
    require(len(records)==n*2,'raw positions did not preserve both views')
    result=np.empty((n,2),dtype=np.float64)
    for j,r in enumerate(records):
        require(set(r)=={'id','view','label_logits'}
                and type(r['id']) is int and type(r['view']) is int
                and (r['id'],r['view'])==divmod(j,2)
                and len(r['label_logits'])==2 and all(map(bf16_scalar,r['label_logits'])),
                'raw position labels are not lossless BF16 or exact view order')
        a,b=r['label_logits']
        result[r['id'],r['view']]=float(a)-float(b)
    return result


def geometry(raw,truth):
    require(raw.shape==(len(truth),2) and raw.dtype==np.float64 and np.isfinite(raw).all()
            and np.isin(truth,['A','B']).all(),'invalid signed comparison shape')
    f,m=raw.T
    c=(f+m)/2
    d=(f-m)/2
    y=np.where(truth=='A',1.,-1.)
    g=y*d
    p=np.abs(c)
    pooled=g>0
    robust=g>p
    wrong=g<0
    tied=g==0
    fail=pooled & (g<p)
    boundary=pooled & (g==p)
    left=y*f
    right=-y*m
    require(np.array_equal(d+c,f) and np.array_equal(c-d,m)
            and np.array_equal(g+y*c,left) and np.array_equal(g-y*c,right)
            and np.array_equal((left+right)/2,g),
            'floating-point geometry missed exact original A/B margin identities')
    require(np.array_equal(pooled,((left+right)/2)>0)
            and np.array_equal(robust,(left>0)&(right>0))
            and np.array_equal(fail,pooled & ((left<0)|(right<0)))
            and np.array_equal(boundary,pooled & ((left==0)|(right==0)))
            and np.equal(robust.astype(int)+wrong+tied+fail+boundary,1).all()
            and np.array_equal(pooled,robust|fail|boundary),
            'exact strict tie, pooled sign or mirror-order decomposition differs')
    events=np.stack((robust,pooled,wrong,tied,fail,boundary,fail|boundary),axis=-1).astype(np.int64)
    return {'events':events,'c':c,'d':d,'g':g}


def quotient(a,b):
    return None if b==0 else float(a/b)


def describe_position(geom):
    c=geom['c']
    d=geom['d']
    g=geom['g']
    abs_c=np.abs(c)
    abs_d=np.abs(d)
    denom=abs_c+abs_d
    have=denom>0
    positive=g>0

    def subset(mask):
        x=abs_c[mask & have]/denom[mask & have]
        return {'cases':int(mask.sum()),'ratio_defined':len(x),
                'zero_denominator':int(np.count_nonzero(mask & ~have)),
                'mean_center':float(c[mask].mean()) if mask.any() else None,
                'mean_absolute_center':float(abs_c[mask].mean()) if mask.any() else None,
                'mean_absolute_source_preference':float(abs_d[mask].mean()) if mask.any() else None,
                'mean_gold_evidence_margin':float(g[mask].mean()) if mask.any() else None,
                'normalized_abs_center_mean':float(x.mean()) if len(x) else None,
                'normalized_abs_center_median':float(np.median(x)) if len(x) else None}
    return {'all':subset(np.ones(g.shape,dtype=bool)),'pooled_correct':subset(positive)}


def point(values):
    n=values.shape[0]
    counts=dict(zip(BASE_EVENTS,map(int,values.sum(axis=0)),strict=True))
    pooled=counts['pooled_correct']
    robust=counts['complete_both']
    require(pooled-robust==counts['order_loss_among_all'],'point decomposition lost cases')
    return {'seed_case_cells':n,'counts':counts,'rates':{k:v/n for k,v in counts.items()},
            'robust_among_pooled_correct':{'numerator':robust,'denominator':pooled,'rate':quotient(robust,pooled)},
            'one_wrong_among_pooled_correct':quotient(counts['adequate_one_wrong'],pooled),
            'one_tie_among_pooled_correct':quotient(counts['adequate_one_tie'],pooled)}


def estimands(sums,n):
    rates=np.asarray(sums,dtype=float)/n
    pool=sums[...,1]
    strict=np.full(np.shape(pool),np.nan)
    np.divide(sums[...,0],pool,out=strict,where=pool>0)
    return np.concatenate((rates,-rates[...,6:7],strict[...,None]),axis=-1)


def effects(data,cfg,lock):
    tags=[key(x) for x in cfg['checkpoints']]
    raw=np.stack([[data[tag][p]['events'] for p in PATHS] for tag in tags])
    labels=np.asarray([[tags.index(f'{s}-lower_lr_kl05-{side}') for side in ('kam','dot')] for s in SEEDS])
    base=tags.index(UNT)
    n=lock['held_rows']
    require(raw.shape==(len(tags),2,n,len(BASE_EVENTS)),'paired resampling roster differs')

    def contrasts(x):
        pair=x[...,labels,:,:]
        # axes after the paired advanced index are seed, matched arm, context, event.
        pair_agg=pair.sum(axis=-4)
        kam_m_dot=estimands(pair_agg[...,0,:,:],n*len(SEEDS))-estimands(pair_agg[...,1,:,:],n*len(SEEDS))
        untouched=estimands(x[...,base,0,:],n)-estimands(x[...,base,1,:],n)
        return np.stack((kam_m_dot[...,0,:],kam_m_dot[...,1,:],untouched,
                         kam_m_dot[...,0,:]-kam_m_dot[...,1,:]),axis=-2)

    names=('kam_minus_dot_full','kam_minus_dot_anchor_window','untouched_full_minus_anchor_window',
           'difference_of_kam_minus_dot_full_and_window')
    ns=lock['bootstrap']['draws']
    rng=np.random.default_rng(lock['bootstrap']['seed'])
    observed=contrasts(raw.sum(axis=2))
    chunks=[]
    for start in range(0,ns,128):
        sample=rng.integers(n,size=(min(128,ns-start),n))
        # common title-component indices across every checkpoint and condition
        counts=raw[:,:,sample,:].sum(axis=3).transpose(2,0,1,3)
        chunks.append(contrasts(counts))
    boots=np.concatenate(chunks)
    require(np.allclose(observed[:,0],observed[:,1]+observed[:,7],atol=1e-12,rtol=0)
            and np.allclose(boots[...,0],boots[...,1]+boots[...,7],atol=1e-12,rtol=0),
            'paired draw decompositions do not close')
    components=estimands(raw.sum(axis=2),n)
    per_seed=components[labels[:,0]]-components[labels[:,1]]

    def finite(v): return float(v) if isfinite(float(v)) else None

    output={}
    for j,name in enumerate(names):
        out={}
        for k,metric in enumerate(METRICS):
            defined=boots[np.isfinite(boots[:,j,k]),j,k]
            level=np.quantile(defined,[.025,.975]).tolist() if len(defined) else None
            out[metric]={'point':finite(observed[j,k]),'paired_source_95':level,'finite_resamples':len(defined)}
            if j in (0,1):
                out[metric]['per_seed_point']=[finite(z) for z in per_seed[:,j,k]]
            elif j==3:
                out[metric]['per_seed_point']=[finite(z) for z in per_seed[:,0,k]-per_seed[:,1,k]]
        output[name]=out
    return output


def published_parity(data,legacy,truth,private,old,tol):
    rows=private['rows']
    scopes={'all':np.arange(len(rows)),
            'masculine':np.flatnonzero([r['pronoun_stratum']=='masculine' for r in rows]),
            'feminine':np.flatnonzero([r['pronoun_stratum']=='feminine' for r in rows]),
            'context_control_active':np.flatnonzero([r['scope_active'] for r in rows])}
    scopes={k:i for k,i in scopes.items() if len(i)}
    published=old['by_checkpoint_context_and_strata']
    require(set(published)==set(data)==set(legacy),'original source analysis checkpoint roster changed')
    rho=0.
    comparisons=0
    for tag in data:
        require(set(published[tag])==set(PATHS)==set(data[tag])==set(legacy[tag]),'original full/window modes differ')
        for p in PATHS:
            require(set(published[tag][p])==set(scopes),'original held reporting strata differ')
            features=data[tag][p]['events']
            for name,where in scopes.items():
                repeated=evaluate(legacy[tag][p][where],truth[where])
                prior=published[tag][p][name]
                require(set(repeated)==set(prior) and repeated['complete_both_exact']['correct']==int(features[where,0].sum())
                        and repeated['pooled']['correct']==int(features[where,1].sum())
                        and repeated['pooled']['ties']==int(features[where,3].sum()),
                        'independent strict/pooled counts differ from the original reducer')
                for cell in repeated:
                    a,b=repeated[cell],prior[cell]
                    require(a.keys()==b.keys() and all(v==b[k] for k,v in a.items() if k!='binary_nll'),
                            'historical decision counts or exact metrics failed parity')
                    if 'binary_nll' in a:
                        z=abs(a['binary_nll']-b['binary_nll'])
                        require(isfinite(z) and z<=tol,'original NLL metric cross-platform tolerance missed')
                        rho=max(rho,z)
                    comparisons+=1
    return {'exact_decision_metrics':True,'original_checkpoint_mode_stratum_view_cells':comparisons,
            'max_reconstructed_original_nll_abs_difference':rho,'maximum_allowed_nll_difference':tol,
            'pools_ties_and_complete_checked_independently':True}


def authorize(args,cfg,lock):
    pins=lock['e191_pins']
    dev=verify_dev_gate(args.dev_gate,pins['dev_gate_sha256'],cfg)
    require(dev['aggregate_only'] is True,'original development decision was not the approved aggregate')
    s=checked(args.source,pins['held_source_sha256'])
    require(s['study']==cfg['study'] and s['role']=='held' and s['rows']==lock['held_rows']
            and s['dev_decision_sha256']==pins['dev_gate_sha256'] and s['scorer_sha256']==pins['held_labels_sha256']
            and s['presentations']==2*lock['held_rows'] and s['source_pin']==cfg['source_qualification_sha256']
            and s['plan_sha256']==digest(HERE/'plan.json') and s['protocol_sha256']==digest(HERE/'PROTOCOL.md')
            and s['role_private_paths_separate'] is True,
            'held source/custody was not authorized by the original frozen decision')
    checked(args.run/'terminal.json',pins['held_terminal_sha256'])
    authentic=SimpleNamespace(role='held',run=args.run,source=args.source,source_sha=pins['held_source_sha256'],
                               seal=pins['held_score_sha256'])
    source,legacy=authenticated_scores(authentic,cfg)
    require(source==s,'held receipt changed during authenticated readback')
    seal=checked(args.run/'score-seal.json',pins['held_score_sha256'])
    old=checked(args.original_aggregate,pins['held_aggregate_sha256'])
    require(old['role']=='held' and old['study']==cfg['study'] and old['rows']==lock['held_rows']
            and old['score_complete'] is True and old['aggregate_only'] is True
            and old['score_seal_sha256']==pins['held_score_sha256']
            and old['source_receipt_sha256']==pins['held_source_sha256']
            and old['dev_decision_sha256']==pins['dev_gate_sha256']
            and old['plan_sha256']==digest(HERE/'plan.json') and old['protocol_sha256']==digest(HERE/'PROTOCOL.md'),
            'prior held aggregate does not trace to the original score, role or dev gate')
    sources={}
    for tag,original in legacy.items():
        r=checked(args.run/f'private-{tag}.json',seal['scores'][tag])
        sources[tag]={}
        for mode in PATHS:
            x=raw_position_margins(r['by_mode'][mode],lock['held_rows'])
            require(np.array_equal(x[:,0],original[mode][:,0]) and
                    np.array_equal(-x[:,1],original[mode][:,1]),'independent raw-margin scorer changed E191 orientation')
            sources[tag][mode]=x
    return s,legacy,old,sources


def run(args):
    cfg,lock=edition_lock()
    src,legacy,old,raw=authorize(args,cfg,lock)
    pin=lock['e191_pins']['held_labels_sha256']
    private=checked(args.gold,pin)
    require(private['study']==cfg['study'] and private['role']=='held'
            and [r['id'] for r in private['rows']]==list(range(lock['held_rows']))
            and all(r['winner'] in ('A','B') and r['nearest'] in ('A','B')
                    and r['pronoun_stratum'] in ('masculine','feminine')
                    and type(r['scope_active']) is bool for r in private['rows'])
            and sum(r['scope_active'] for r in private['rows'])==src['context_control_active_cases'],
            'protected scorer roster and E191 orientation are inconsistent')
    truth=np.asarray([r['winner'] for r in private['rows']])
    data={t:{p:geometry(a,truth) for p,a in modes.items()} for t,modes in raw.items()}
    audit=published_parity(data,legacy,truth,private,old,lock['nll_readback_platform_atol'])

    def summarize(g):
        return {**point(g['events']),'margin_geometry':describe_position(g)}
    by_checkpoint={tag:{mode:summarize(v) for mode,v in modes.items()} for tag,modes in data.items()}

    def merge(items):
        return {k:np.concatenate([x[k] for x in items],axis=0) for k in items[0]}
    fixed_seed={arm:{p:summarize(merge([data[f'{seed}-lower_lr_kl05-{arm}'][p] for seed in SEEDS]))
                     for p in PATHS} for arm in ('kam','dot')}
    result={'study':lock['study'],'scope':lock['conditional_scope'],'historical_role':'held','held_rows':lock['held_rows'],
            'paths':PATHS,'seed_order':SEEDS,'preserved_e191_pins':lock['e191_pins'],
            'e204_protocol_sha256':digest(HERE/'ORDER_AUDIT_PROTOCOL.md'),
            'e204_lock_sha256':digest(HERE/'ORDER_AUDIT_LOCK.json'),
            'original_auth_and_aggregate_parity':audit,'bootstrap':lock['bootstrap'],
            'by_checkpoint':by_checkpoint,'fixed_seed_arm':fixed_seed,
            'untouched':by_checkpoint[UNT],
            'paired_effects':effects(data,cfg,lock),
            'algebra':'strict both = pooled correct minus adequate signs lost to order, with exact ties counted as failures',
            'original_gates_unchanged':True,'aggregate_only':True,'private_rows_exported':False,
            'fresh_model_inference':False,'confirmatory_generalization':False}
    print('E204 aggregate-only diagnosis',write(args.output,result,sync=True))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for name in ('run','source','dev-gate','gold','original-aggregate','output'):
        p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
