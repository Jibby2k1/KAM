"""A locked initialization-only cross on frozen rank-four K1 features."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
RCP=ROOT/'receipts'
PREV=ROOT.parent/'decoder_global_readout_e183'
sys.path.insert(0,str(PREV))
import run_e183 as earlier
old,prior,parent,four=earlier.old,earlier.prior,earlier.parent,earlier.four
N,R=earlier.N,earlier.R
SEEDS,BRANCHES=earlier.SEEDS,earlier.BRANCHES
EARLY,LATE=earlier.EARLY,earlier.LATE
PLAN=json.loads((ROOT/'design.json').read_bytes())


def need(ok,reason):
    if not ok: raise ValueError(reason)


def load(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def save(name,obj):
    p=RCP/name
    body=(json.dumps(obj,sort_keys=True,indent=2)+'\n').encode()
    with p.open('xb') as handle: handle.write(body)
    return sha256(body).hexdigest()


def maxabs(x):
    return float(np.max(np.abs(x)))


def inputs():
    sources={f:digest(ROOT/f) for f in ('PROTOCOL.md','design.json','run_e185.py')}
    need(sources==load(RCP/'design-lock.json')['source_sha256'],'E185 preregistered source changed')
    archive=PREV/'public-e183'
    need(digest(archive/'SHA256SUMS')==PLAN['e183_package_sha256'],'public E183 package differs')
    for line in (archive/'SHA256SUMS').read_text().splitlines():
        h,n=line.split(maxsplit=1)
        need(digest(archive/n)==h,'E183 public source differs')
    fit=PREV/'receipts/fit-development-qualification.json'
    held=PREV/'receipts/held-outcome.json'
    params=PREV/'receipts/private-fits.json'
    need(digest(fit)==PLAN['e183_original_fit_dev_sha256'] and digest(held)==PLAN['e183_held_commitment_sha256'],
         'E183 original source receipts differ')
    q=load(fit)
    committed=load(held)
    need(q['status']=='held_authorized' and digest(params)==q['fit_params_sha256']==committed['fit_params_sha256'],'frozen warm weights differ')
    need(all(cert['certificate_passed'] and cert['scalars']==PLAN['scalar_weights'] for group in q['optimization_certificates'].values()
             for cert in group.values()),'warm reference has missing optimization certificate')
    ancestor,bases=earlier.inputs()
    need(ancestor==q['input_pins']==committed['input_pins'],'ancestor source differs from frozen warm fit')
    weights={seed:{b:np.asarray(m) for b,m in group.items()} for seed,group in load(params).items()}
    need(set(weights)=={str(s) for s in SEEDS} and all(set(x)==set(BRANCHES) for x in weights.values())
         and all(w.shape==(R,N) and np.isfinite(w).all() for x in weights.values() for w in x.values()),'warm parameter shapes differ')
    return {'study':sources,'earlier':ancestor,'e183_public':digest(archive/'SHA256SUMS'),'e183_weight_sha256':digest(params),
            'e183_fit_dev_sha256':digest(fit),'e183_held_sha256':digest(held)},bases,weights


def prior_roster():
    known,counts=earlier.reserved_ids()
    q=load(PREV/'receipts/fit-development-qualification.json')
    h=load(PREV/'receipts/held-outcome.json')
    held=prior.ids(old.episode(earlier.PLAN['held']))
    need(sha256(''.join(held).encode()).hexdigest()==h['held_set_sha256'],'archived E183 prior roster differs')
    e183={'fit':q['fit_episode_ids_private'],'dev':q['development_episode_ids_private'],'held':held}
    for role,ids in e183.items():
        counts['E183-'+role]=len(ids)
        known|=set(ids)
    other=(earlier.PLAN,four.PLAN,parent.PLAN,load(ROOT.parent/'decoder_conditioning_e179/design.json'))
    reserved={p[k]['seed'] for p in other for k in ('dev','held')}
    reserved.update(p[k] for p in other for k in ('fixture_seed','bootstrap_seed'))
    reserved.add(earlier.PLAN['fit']['seed'])
    reserved.update(s['seed'] for s in parent.prior_panel_specs().values())
    now={PLAN['fixture_seed'],PLAN['held']['seed'],PLAN['bootstrap_seed']}
    need(len(now)==3 and not (now&reserved),'E185 seed was already reserved')
    return known,counts


def online(stock,z,labels,init):
    eps,time,classes=stock.shape
    need(classes==N==8 and z.shape==(eps,time,R) and labels.shape==(eps,time) and init.shape==(R,N),
         'episode geometry or initialization shape differs')
    weights=np.broadcast_to(init.T,(eps,N,R)).copy()
    need(weights.size==eps*PLAN['scalar_weights'],'online head budget differs')
    norm2=np.sum(z*z,axis=-1)
    need(np.isfinite(norm2).all() and (norm2>PLAN['denominator_floor']).all(),'normalized update denominator invalid')
    directions=z/norm2[...,None]
    predictions=np.empty_like(stock,dtype=np.float64)
    for t in range(time):
        probability=old.softmax(stock[:,t]+np.einsum('ncd,nd->nc',weights,z[:,t]))
        predictions[:,t]=probability
        residual=old.EYE[labels[:,t]]-probability
        weights*=PLAN['decay']
        weights+=PLAN['update_rate']*residual[...,None]*directions[:,t,None,:]
    return predictions


def predict(panel,encoded,weights):
    labels=panel.states[:,1:]
    result, checks={},{}
    for seed,arm in encoded.items():
        stock,z=arm['stock'],np.zeros((R,N),dtype=np.float64)
        predictions={'stock-frozen':old.softmax(stock.astype(np.float64))}
        maxima={}
        for branch in BRANCHES:
            rows=arm[branch]
            direct=earlier.predict(arm,branch,weights[seed][branch])
            predictions[branch+'-initialized-frozen']=direct
            zero=online(stock,rows,labels,z)
            warm=online(stock,rows,labels,weights[seed][branch])
            need(np.array_equal(zero[:,0],predictions['stock-frozen'][:,0]),'zero initial prediction differs from frozen stock')
            error=maxabs(warm[:,0]-direct[:,0])
            match=maxabs(zero-four.unit_feature_reference(stock,rows,labels))
            need(max(error,match)<=PLAN['first_or_reference_probability_atol'],'initialized first view or independent zero control differs')
            predictions[branch+'-zero']=zero
            predictions[branch+'-warm']=warm
            maxima[branch]={'warm_first_vs_frozen_max_abs':error,'zero_vs_independent_unit_rule_max_abs':match}
        result[seed]=predictions
        checks[seed]=maxima
    return result,checks


def fixture(bases,weights,known):
    start=perf_counter()
    spec={**PLAN['held'],'seed':PLAN['fixture_seed'],'episodes':PLAN['profile_episodes']}
    panel=old.episode(spec)
    ids=prior.ids(panel)
    need(not (set(ids)&known),'fixture overlaps prior source')
    tiny=old.episode({**spec,'episodes':2,'switches':[2,4,5]},8)
    count=old.exact_bayes(tiny)
    error=maxabs(count-old.enumeration_reference(tiny))
    need(error<=1e-12,'count differs from exact short enumeration')
    f=tiny.states.copy(); f[:,4:]=(f[:,4:]+1)%N
    altered=type(tiny)(f,tiny.first_map,tiny.second_map,tiny.switches,tiny.spec)
    need(np.array_equal(count[:,:4],old.exact_bayes(altered)[:,:4]),'count read unseen labels')
    _=old.exact_bayes(panel)
    full=earlier.features(panel,bases)
    original,check=predict(panel,full,weights)
    args=panel.states[:,1:].copy(); cut=21
    args[:,cut]=(args[:,cut]+1)%N
    visible=np.column_stack((np.full(len(panel.states),old.TASK_MARKER),panel.states[:,:-1]))
    future,pad=visible.copy(),visible.copy()
    future[:,cut:]=(future[:,cut:]+1)%N; pad[:,cut:]=old.PAD_MARKER
    for seed,arm in full.items():
        net=old.load_decoder(int(seed),'K1',digest)
        before=old.one_forward(net,visible); after=old.one_forward(net,future); padded=old.one_forward(net,pad)
        need(all(np.array_equal(before[b][:,:cut],after[b][:,:cut]) and np.array_equal(before[b][:,:cut],padded[b][:,:cut]) for b in before),
             'held-equivalent frozen reader leaks unseen suffix or padding')
        for b in BRANCHES:
            for style,W in (('zero',np.zeros((R,N))),('warm',weights[seed][b])):
                different=online(arm['stock'],arm[b],args,W)
                ref=original[seed][b+'-'+style]
                need(np.array_equal(different[:,:cut+1],ref[:,:cut+1]) and not np.array_equal(different[:,cut+1],ref[:,cut+1]),
                     'pending-label causality fixture differs')
    return {'exact_enumeration_error':error,'count_prefix_guard_exact':True,'future_pad_exact':True,
            'warm_and_zero_pending_label_exact':True,'references':check},ids,perf_counter()-start


def prepare():
    start=perf_counter()
    pins,bases,weights=inputs()
    known,counts=prior_roster()
    diagnostics,ids,profile=fixture(bases,weights,known)
    projected=profile*PLAN['profile_slack']*PLAN['held']['episodes']/PLAN['profile_episodes']
    admission=projected<=PLAN['runtime_projection_limit_seconds'] and inputs()[0]==pins
    p=save('pre-held-qualification.json',{'status':'held_authorized' if admission else 'preheld_stop',
         'held_generated':False,'source_pins':pins,'runtime':prior.runtime(),'prior_counts':counts,'fixture':diagnostics,
         'fixture_ids_private':ids,'profile_projected_seconds':projected,'qualification_seconds':perf_counter()-start,
         'planned_work':{'online_arms_per_checkpoint':4,'local_scalars':PLAN['scalar_weights'],'updates_per_episode':old.STEPS,
                         'warm_parameters_fixed':True,'frozen_oracles_costed_separately':True}})
    print(json.dumps({'qualification_sha256':p,'held_authorized':admission,'projected_seconds':projected}))


def grade(predictions,target,panel):
    scores={}
    for individual in predictions.values():
        for name,value in individual.items():
            scores.setdefault(name,[]).append(parent.metrics(value,target,panel))
    count=parent.metrics(old.exact_bayes(panel),target,panel)
    scores['exact-count']=[count]*len(SEEDS)
    return {arm:{m:np.stack([v[m] for v in ep]) for m in ep[0]} for arm,ep in scores.items()}


def summarize(table):
    rng=np.random.default_rng(PLAN['bootstrap_seed'])
    resamples={metric:rng.integers(values.shape[1],size=(PLAN['bootstrap_draws'],values.shape[1]))
               for metric,values in table['stock-frozen'].items()}
    out={}
    def add(name,terms):
        comparisons={}
        for metric,indices in resamples.items():
            d=sum(mult*table[arm][metric] for mult,arm in terms)
            seeds=d.mean(axis=1)
            boot=d.mean(axis=0)[indices].mean(axis=1)
            comparisons[metric]={'delta':float(seeds.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),
                                 'per_checkpoint':seeds.tolist(),'positive':int(sum(seeds>0)),'negative':int(sum(seeds<0))}
        out[name]=comparisons
    def pair(arm,baseline): add(arm+' minus '+baseline,((1,arm),(-1,baseline)))
    for style in ('zero','warm','initialized-frozen'):
        pair('route-'+style,'dense-'+style)
    pair('route-warm','dense-zero')
    add('gap interaction',((1,'route-warm'),(-1,'dense-warm'),(-1,'route-zero'),(1,'dense-zero')))
    for b in BRANCHES:
        pair(b+'-warm',b+'-zero');pair(b+'-warm',b+'-initialized-frozen')
    for arm in table:
        if arm!='exact-count': pair(arm,'exact-count')
        if arm not in ('exact-count','stock-frozen'): pair(arm,'stock-frozen')
    means={a:{m:float(x.mean()) for m,x in cols.items()} for a,cols in table.items()}
    return means,out


def decisions(contrasts):
    gap=PLAN['minimum_early_effect_nats']; cap=PLAN['noninferiority_upper_nats']; k=PLAN['minimum_checkpoint_directions']
    def early_gain(x):
        return x['delta']<=-gap and x['ci95'][1]<0 and x['negative']>=k
    warms={}
    for arm in BRANCHES:
        c=contrasts[arm+'-warm minus '+arm+'-zero']
        checks={'early_absolute_gain':early_gain(c[EARLY]),'retained_noninferior':c[LATE]['ci95'][1]<=cap}
        warms[arm]={'checks':checks,'passed':all(checks.values())}
    reference=contrasts['route-zero minus dense-zero'][EARLY]
    warm_gap=contrasts['route-warm minus dense-warm']; strong=contrasts['route-warm minus dense-zero']
    joint={'route_within_feature_passes':warms['route']['passed'],
           'zero_dense_gap_replicated':reference['delta']>=gap and reference['ci95'][0]>0 and reference['positive']>=k,
           'early_gap_interaction':early_gain(contrasts['gap interaction'][EARLY]),
           'warm_route_early_noninferior_to_warm_dense':warm_gap[EARLY]['ci95'][1]<=cap,
           'warm_route_retained_noninferior_to_warm_dense':warm_gap[LATE]['ci95'][1]<=cap,
           'warm_route_early_noninferior_to_zero_dense':strong[EARLY]['ci95'][1]<=cap,
           'warm_route_retained_noninferior_to_zero_dense':strong[LATE]['ci95'][1]<=cap}
    return {'within_feature':warms,'joint_gates':joint,'joint_gap_recovery':all(joint.values())}


def held():
    start=perf_counter(); authorization=RCP/'pre-held-qualification.json'; q=load(authorization)
    need(q['status']=='held_authorized' and not q['held_generated'] and not (RCP/'held-outcome.json').exists(),'held is not authorized')
    pins,bases,weights=inputs()
    need(pins==q['source_pins'] and q['runtime']==prior.runtime(),'source or runtime differs after locking')
    known,_=prior_roster()
    panel=old.episode(PLAN['held']); ids=prior.ids(panel)
    need(not (set(ids)&(known|set(q['fixture_ids_private']))),'fresh held overlaps prior role or fixture')
    receipt_hash=sha256(''.join(ids).encode()).hexdigest()
    encoded=earlier.features(panel,bases); geometry,bad=earlier.geometry(encoded)
    if bad:
        print(save('held-geometry-stop.json',{'failures':bad,'geometry':geometry,'held_set_sha256':receipt_hash,'model_predictions_opened':False})); return
    predictions,parity=predict(panel,encoded,weights)
    # The analytic emission distribution is opened here for grading, after all feature predictions have completed.
    truth=panel.emissions()
    table=grade(predictions,truth,panel)
    means,contrasts=summarize(table)
    total=perf_counter()-start+q['qualification_seconds']
    need(total<=PLAN['runtime_hard_limit_seconds'] and pins==inputs()[0],'work budget or frozen weight custody differs')
    result={'preheld_sha256':digest(authorization),'input_pins':pins,'held_episode_hash':receipt_hash,'held_source':prior.panel_summary(panel),
            'held_overlap_count':0,'geometry':geometry,'parity_checks':parity,'means':means,'paired_contrasts':contrasts,
            'decisions':decisions(contrasts),'elapsed_seconds':total,
            'online_matched_work':{**q['planned_work'],'actual_updates_per_online_arm_per_checkpoint':len(ids)*old.STEPS},
            'analytic_emissions_used_only_after_feature_predictions':True}
    print(json.dumps({'held_outcome_sha256':save('held-outcome.json',result),'decisions':result['decisions']}))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('prepare','held'));args=parser.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    (prepare if args.stage=='prepare' else held)()
