"""One certified globally optimized four-coordinate correction study."""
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
ANCESTOR=ROOT.parent/'decoder_conditioning_e181'
sys.path.insert(0,str(ANCESTOR))
import run_e181 as four
old, prior, parent = four.old, four.prior, four.parent
PLAN=json.loads((ROOT/'design.json').read_bytes())
R=PLAN['rank']
N=old.N
RIDGE=PLAN['ridge_lambda']
SEEDS=four.SEEDS
BRANCHES=four.BRANCHES
EARLY,LATE=four.EARLY,four.LATE


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(name,record):
    p=RCP/name
    payload=(json.dumps(record,sort_keys=True,indent=2)+'\n').encode()
    with p.open('xb') as stream:
        stream.write(payload)
    return sha256(payload).hexdigest()


def maxabs(values):
    return float(np.max(np.abs(values)))


def inputs():
    hashes={name:digest(ROOT/name) for name in ('PROTOCOL.md','design.json','run_e183.py')}
    need(hashes==load(RCP/'design-lock.json')['source_sha256'],'E183 source differs from locked protocol')
    public=ANCESTOR/'public-e181'
    manifest=public/'SHA256SUMS'
    stop=ANCESTOR/'receipts/development-qualification.json'
    need(digest(manifest)==PLAN['e181_public_manifest_sha256'] and digest(stop)==PLAN['e181_development_sha256'],
         'E181 source receipt changed')
    for line in manifest.read_text().splitlines():
        sha,name=line.split(maxsplit=1)
        need(digest(public/name)==sha,'E181 public files changed')
    need(digest(ANCESTOR/'run_e181.py')==digest(public/'run_e181.py'),'inherited feature code differs')
    fixed,bases=four.inputs()
    return {'study':hashes,'e181_manifest':digest(manifest),'e181_stop':digest(stop),'feature_ancestry':fixed},bases


def reserved_ids():
    known,coverage=four.reserved()
    e181=load(ANCESTOR/'receipts/development-qualification.json')
    need(not e181['held_generated'] and e181['map_sha256'] is None,'E181 held reservation changed')
    e181_ids=e181['development_identities_private']
    coverage['E181-dev']=len(e181_ids)
    fresh={PLAN[key]['seed'] for key in ('fit','dev','held')}|{PLAN['fixture_seed'],PLAN['bootstrap_seed']}
    parents=(four.PLAN,parent.PLAN,load(ROOT.parent/'decoder_conditioning_e179/design.json'))
    occupied={p[k]['seed'] for p in parents for k in ('dev','held')}
    occupied.update(p[k] for p in parents for k in ('fixture_seed','bootstrap_seed'))
    occupied.update(x['seed'] for x in parent.prior_panel_specs().values())
    need(len(fresh)==5 and not (fresh&occupied),'fresh seed already reserved')
    return known|set(e181_ids),coverage


def features(panel,bases):
    set_=four.project(panel,bases)
    skipped=('pca8-route','pca8-dense')
    return {seed:{name:value for name,value in record.items() if name not in skipped} for seed,record in set_.items()}


def geometry(encoded):
    diagnostics,failures={},[]
    for seed,arm in encoded.items():
        diagnostics[seed]={}
        for method in BRANCHES:
            z=arm[method].reshape(-1,R)
            norm= np.sum(z*z,axis=1)
            cov=z.T@z/len(z)
            eig=np.linalg.eigvalsh(cov)[::-1]
            svd=np.linalg.svd(z,compute_uv=False)**2/len(z)
            n=int(np.count_nonzero(eig>eig[0]*PLAN['rank_relative_cutoff']))
            s=int(np.count_nonzero(svd>svd[0]*PLAN['rank_relative_cutoff']))
            tests={'rank':n==s==R,'finite_norm':bool(np.isfinite(z).all()) and maxabs(norm-1)<=1e-10,
                   'spectrum_agree':maxabs(eig-svd)<=1e-10}
            failures.extend({'seed':seed,'branch':method,'reason':name} for name,ok in tests.items() if not ok)
            diagnostics[seed][method]={'rank':n,'svd_rank':s,'eigenvalues_descending':eig.tolist(),
                'participation_ratio':float(eig.sum()**2/np.sum(eig*eig)), 'rows':len(z), 'gates':tests}
    return diagnostics,failures


def arrays(arm, method, truth):
    return arm[method].reshape(-1,R), arm['stock'].reshape(-1,N).astype(np.float64), truth.reshape(-1,N)


def evaluate(x,base,y,W,derivatives=0):
    logits=base+x@W
    shifted=logits-logits.max(axis=1,keepdims=True)
    exps=np.exp(shifted)
    normalizer=exps.sum(axis=1,keepdims=True)
    logp=shifted-np.log(normalizer)
    F=float(-np.mean(np.sum(y*logp,axis=1))+0.5*RIDGE*np.sum(W*W))
    if derivatives==0:
        return F
    p=exps/normalizer
    g=x.T@(p-y)/len(x)+RIDGE*W
    if derivatives==1:
        return F,g
    prob_cov=-p[:,:,None]*p[:,None,:]
    diagonal=np.arange(N)
    prob_cov[:,diagonal,diagonal]+=p
    H=np.einsum('ia,ib,icd->acbd',x,x,prob_cov,optimize=True).reshape(R*N,R*N)/len(x)
    H.flat[::R*N+1]+=RIDGE
    return F,g,H


def solve(x,base,y):
    need(x.shape==(len(y),R) and base.shape==y.shape==(len(x),N), 'fit layouts changed')
    need(np.isfinite(x).all() and np.isfinite(base).all() and np.isfinite(y).all()
         and maxabs(y.sum(axis=1)-1)<=1e-12 and (y>=0).all(),'invalid soft targets or frozen features')
    W=np.zeros((R,N),dtype=np.float64)
    initial=evaluate(x,base,y,W)
    evals=1
    certificate=None
    for step in range(PLAN['maximum_newton_steps']+1):
        F,g,H=evaluate(x,base,y,W,2)
        evals+=1
        gn=float(np.linalg.norm(g))
        certificate=gn*gn/(2*RIDGE)
        need(maxabs(H-H.T)<=1e-12 and np.isfinite(H).all(),'float64 Hessian symmetry failed')
        if gn<=PLAN['gradient_norm_limit']:
            break
        if step==PLAN['maximum_newton_steps']:
            break
        direction=-np.linalg.solve(H,g.ravel()).reshape(R,N)
        directional=float(np.sum(direction*g))
        need(directional<0,'Newton update is not descending')
        for backtrack in range(PLAN['maximum_backtracks']+1):
            rate=2.0**-backtrack
            test=W+rate*direction
            trial=evaluate(x,base,y,test)
            evals+=1
            if trial<=F+PLAN['armijo_fraction']*rate*directional:
                W=test
                break
        else:
            break
    eigen_min=float(np.linalg.eigvalsh(H)[0])
    passed=gn<=PLAN['gradient_norm_limit'] and certificate<=PLAN['objective_suboptimality_limit'] \
        and F<=initial+1e-14 and eigen_min>=RIDGE*(1-1e-8)
    return W,{'objective_zero':initial,'objective_fit':F,'gradient_l2':gn,'suboptimality_bound':certificate,
              'hessian_min_eigenvalue':eigen_min,'newton_updates':step,'objective_evaluations':evals,
              'fit_rows':len(x),'scalars':W.size,'certificate_passed':bool(passed)}


def predict(arm,method,W):
    return old.softmax(arm['stock'].astype(np.float64)+arm[method]@W)


def fixture(bases):
    start=perf_counter()
    rng=np.random.default_rng(PLAN['fixture_seed'])
    x=rng.normal(size=(31,R)); x/=np.linalg.norm(x,axis=1,keepdims=True)
    b=rng.normal(size=(len(x),N))
    ref=old.softmax(b)
    zero,cert=solve(x,b,ref)
    need(cert['certificate_passed'] and np.count_nonzero(zero)==0,'known optimum fixture differs')
    y=old.softmax(rng.normal(size=b.shape))
    W=rng.normal(size=(R,N))
    direction=rng.normal(size=W.shape); direction/=np.linalg.norm(direction)
    h=PLAN['finite_difference_step']
    F,g,hessian=evaluate(x,b,y,W,2)
    V=(evaluate(x,b,y,W+h*direction,1),evaluate(x,b,y,W-h*direction,1))
    derivative_error=abs((V[0][0]-V[1][0])/(2*h)-np.sum(g*direction))
    hessian_error=maxabs((V[0][1]-V[1][1])/(2*h)-(hessian@direction.ravel()).reshape(R,N))
    opt,fit=solve(x,b,y)
    Q=parent.orthogonal(PLAN['fixture_seed'],R,R)
    rotated,check=solve(x@Q,b,y)
    fidelity=max(maxabs(x@opt-(x@Q)@rotated),abs(fit['objective_fit']-check['objective_fit']))
    need(fit['certificate_passed'] and check['certificate_passed'] and fidelity<=PLAN['fidelity_atol']
         and max(derivative_error,hessian_error)<=PLAN['fidelity_atol'],'gradient, Hessian or rotation fixture failed')
    src={**PLAN['fit'],'episodes':PLAN['profile_episodes'],'seed':PLAN['fixture_seed']}
    panel=old.episode(src)
    small=old.episode({**src,'episodes':2,'switches':[2,4,5]},8)
    count=maxabs(old.exact_bayes(small)-old.enumeration_reference(small))
    need(count<=1e-12,'exact switching-count failed independent enumeration')
    _=old.exact_bayes(panel)
    visible=np.column_stack((np.full(len(panel.states),old.TASK_MARKER),panel.states[:,:-1]))
    altered,padding=visible.copy(),visible.copy()
    cut=21
    altered[:,cut:]=(altered[:,cut:]+1)%N
    padding[:,cut:]=old.PAD_MARKER
    for seed in SEEDS:
        decoder=old.load_decoder(seed,'K1',digest)
        source=old.one_forward(decoder,visible)
        future=old.one_forward(decoder,altered)
        padded=old.one_forward(decoder,padding)
        need(all(np.array_equal(source[key][:,:cut],future[key][:,:cut])
                 and np.array_equal(source[key][:,:cut],padded[key][:,:cut]) for key in source),
             'frozen evidence responds to unseen suffix or right padding')
    encoded=features(panel,bases)
    target=panel.emissions()
    for arm in encoded.values():
        for label in BRANCHES:
            W,summary=solve(*arrays(arm,label,target))
            need(summary['certificate_passed'],'generated profile fit did not certify')
            predict(arm,label,W)
    return {'known_zero_optimum_exact':True,'frozen_suffix_and_right_padding_exact':True,
            'rotation_max_abs':fidelity,'gradient_central_difference_max_abs':float(derivative_error),
            'hessian_central_difference_max_abs':hessian_error,'count_enumerator_max_abs':count},perf_counter()-start


def develop():
    start=perf_counter()
    pinned,bases=inputs()
    reserved,coverage=reserved_ids()
    guard,profile=fixture(bases)
    planned=PLAN['profile_slack']*profile*sum(PLAN[k]['episodes'] for k in ('fit','dev','held'))/PLAN['profile_episodes']
    if planned>=PLAN['runtime_projection_limit_seconds']:
        stop={'status':'runtime_source_stop','projected_seconds':planned,'held_generated':False,'fixture':guard,'input_pins':pinned}
        print(save('fit-development-qualification.json',stop),stop['status']); return
    training=old.episode(PLAN['fit'])
    development=old.episode(PLAN['dev'])
    train_ids=prior.ids(training); dev_ids=prior.ids(development)
    need(not ((set(train_ids)|set(dev_ids))&reserved) and not (set(train_ids)&set(dev_ids)), 'earlier or cross-role episode collision')
    t=features(training,bases); d=features(development,bases)
    g_t,bad_t=geometry(t); g_d,bad_d=geometry(d)
    fit_geometry={'fit':g_t,'development':g_d}
    symptoms=[{'cohort':key,**bad} for key,rows in (('fit',bad_t),('development',bad_d)) for bad in rows]
    fits, diagnostics, dev_score = {},{},{}
    if not symptoms:
        truth=training.emissions()
        for seed,arm in t.items():
            fits[seed]={}; diagnostics[seed]={}
            for label in BRANCHES:
                W,cert=solve(*arrays(arm,label,truth))
                fits[seed][label]=W.tolist(); diagnostics[seed][label]=cert
                if not cert['certificate_passed']:
                    symptoms.append({'cohort':'fit','seed':seed,'branch':label,'reason':'optimization_certificate'})
    if not symptoms:
        # Diagnostics only. This split changes no weight, ridge, source, threshold, or fit decision.
        target=development.emissions()
        for seed,arm in d.items():
            dev_score[seed]={}
            for label in BRANCHES:
                W=np.asarray(fits[seed][label]); p=predict(arm,label,W)
                dev_score[seed][label]={m:float(v.mean()) for m,v in parent.metrics(p,target,development).items()}
    used=perf_counter()-start
    if used>=PLAN['runtime_hard_limit_seconds']:
        symptoms.append({'cohort':'fit_dev','reason':'runtime_hard_limit'})
    need(inputs()[0]==pinned,'original source changed during fit or development')
    seal=save('private-fits.json',fits) if not symptoms else None
    result={'status':'held_authorized' if not symptoms else 'fit_development_source_stop','failures':symptoms,
            'fit_geometry':fit_geometry,'optimization_certificates':diagnostics,'development_aggregate':dev_score,
            'fit_episode_ids_private':train_ids,'development_episode_ids_private':dev_ids,
            'fit_count':len(train_ids),'development_count':len(dev_ids),'prior_role_counts':coverage,
            'held_generated':False,'fit_params_sha256':seal,'runtime':prior.runtime(),'input_pins':pinned,
            'fixture':guard,'projected_seconds':planned,'fit_dev_seconds':used,'ridge':RIDGE}
    fp=save('fit-development-qualification.json',result)
    print(json.dumps({'fit_development_sha256':fp,'status':result['status'],'failures':symptoms,'projected_seconds':planned,
                      'gradient_max':max((v['gradient_l2'] for x in diagnostics.values() for v in x.values()),default=None)}))


def summarize(results):
    table={arm:{label:np.stack([r[label] for r in rows]) for label in rows[0]} for arm,rows in results.items()}
    rng=np.random.default_rng(PLAN['bootstrap_seed'])
    resamples={metric:rng.integers(values.shape[1],size=(PLAN['bootstrap_draws'],values.shape[1]))
               for metric,values in table['frozen'].items()}
    compare=(('route','dense'),('route','frozen'),('dense','frozen'),('route','exact-count'),('dense','exact-count'),('frozen','exact-count'))
    paired={}
    for arm,ref in compare:
        paired[arm+' minus '+ref]={}
        for m,draw in resamples.items():
            d=table[arm][m]-table[ref][m]
            v=d.mean(axis=1)
            bootstrap=d.mean(axis=0)[draw].mean(axis=1)
            paired[arm+' minus '+ref][m]={'delta':float(v.mean()),'ci95':np.quantile(bootstrap,[.025,.975]).tolist(),
                                         'checkpoint_deltas':v.tolist(),'positive_checkpoints':int(sum(v>0)),
                                         'negative_checkpoints':int(sum(v<0))}
    absolute={k:{m:float(r.mean()) for m,r in v.items()} for k,v in table.items()}
    return absolute,paired


def decide(paired):
    margin,ni,k=PLAN['minimum_early_effect_nats'],PLAN['noninferiority_upper_nats'],PLAN['minimum_checkpoint_directions']
    gap=paired['route minus dense'][EARLY]
    retain=paired['route minus dense'][LATE]
    dense=paired['dense minus frozen'][EARLY]
    route=paired['route minus frozen'][EARLY]
    gates={'dense_gap_early':gap['delta']>=margin and gap['ci95'][0]>0 and gap['positive_checkpoints']>=k,
           'absolute_dense_gain_early':dense['delta']<=-margin and dense['ci95'][1]<0 and dense['negative_checkpoints']>=k,
           'retained_dense_noninferior':retain['ci95'][0]>=-ni}
    return {'dense_predictive_utility_gate':all(gates.values()),'dense_criteria':gates,
            'absolute_route_gain_early':route['delta']<=-margin and route['ci95'][1]<0 and route['negative_checkpoints']>=k,
            'both_windows_equivalent':all(item['ci95'][0]>=-ni and item['ci95'][1]<=ni for item in (gap,retain))}


def held():
    start=perf_counter()
    lock_path=RCP/'fit-development-qualification.json'
    lock=load(lock_path)
    need(lock['status']=='held_authorized' and not lock['held_generated'] and not (RCP/'held-outcome.json').exists(),
         'held is blocked before generation')
    pins,bases=inputs()
    need(pins==lock['input_pins'] and lock['runtime']==prior.runtime(),'sources or runtime differ after fit seal')
    weights_path=RCP/'private-fits.json'
    need(digest(weights_path)==lock['fit_params_sha256'],'sealed weights changed')
    fits=load(weights_path)
    reserved,_=reserved_ids()
    panel=old.episode(PLAN['held'])
    ids=prior.ids(panel)
    known=reserved|set(lock['fit_episode_ids_private'])|set(lock['development_episode_ids_private'])
    need(not (set(ids)&known),'held episodes collide with fitted, dev or prior episodes')
    encoded=features(panel,bases)
    diagnostic,invalid=geometry(encoded)
    held_id=sha256(''.join(ids).encode()).hexdigest()
    if invalid:
        print(save('held-geometry-stop.json',{'stage':'visible_geometry','held_set_sha256':held_id,'outcomes_opened':False,
                                               'geometry':diagnostic,'failures':invalid})); return
    # First held outcome access, after all visible-input checks. Neither latent emissions nor labels enter the fit.
    target=panel.emissions()
    count=parent.metrics(old.exact_bayes(panel),target,panel)
    all_metrics={'exact-count':[count]*len(SEEDS)}
    for seed,arm in encoded.items():
        stock=old.softmax(arm['stock'].astype(np.float64))
        all_metrics.setdefault('frozen',[]).append(parent.metrics(stock,target,panel))
        for method in BRANCHES:
            W=np.asarray(fits[seed][method])
            need(W.shape==(R,N) and W.size==32,'frozen fitted width differs')
            p=predict(arm,method,W)
            all_metrics.setdefault(method,[]).append(parent.metrics(p,target,panel))
    absolute,paired=summarize(all_metrics)
    delta=perf_counter()-start+lock['fit_dev_seconds']
    need(delta<=PLAN['runtime_hard_limit_seconds'] and inputs()[0]==pins and digest(weights_path)==lock['fit_params_sha256'],
         'frozen inputs/fit weights or runtime changed during held')
    outcome={'fit_dev_sha256':digest(lock_path),'fit_params_sha256':digest(weights_path),'input_pins':pins,
             'complete_panel':prior.panel_summary(panel),'held_overlap_count':0,'held_set_sha256':held_id,
             'held_geometry':diagnostic,'expected_metrics':absolute,'paired_contrasts':paired,
             'decision':decide(paired),'time_seconds':delta,'held_oracle_is_scoring_only':True}
    print(json.dumps({'outcome_sha256':save('held-outcome.json',outcome),'decision':outcome['decision']}))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('dev','held'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    (develop if args.stage=='dev' else held)()
