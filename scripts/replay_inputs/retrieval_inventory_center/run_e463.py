"""Fresh generated source streams, label-free selection and paired evaluation."""
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import platform
import sys

import numpy as np

from center_e463 import (D, PENALTIES, PROTOCOL, SCALE, Estimate, Unlabeled, digest, donors, fingerprint,
                         pool, solve, tuning_mse, wire, zero_or_global)


SEEDS=(463013,463031,463043,463057,463069)
WORLDS=('inferable','independent')
ROLES={'fit':(0,64),'tune':(100,32),'held':(200,64)}
ARMS=('frozen','global','conditional','donor_shuffle','paired_oracle_evaluation_only')
DRAWS=8192
BSEED=463091


def generate(seed,world,role):
    start,count=ROLES[role]
    queries,keys,labels=[],[],[]
    for i in range(start,start+count):
        rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed,i,463301])))
        cue=rng.normal(size=3)
        cue/=np.linalg.norm(cue)
        direction=rng.normal(size=3)
        direction/=np.linalg.norm(direction)
        hidden=np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed,i,463997])))
        diffuse=hidden.normal(size=3)
        diffuse/=np.linalg.norm(diffuse)
        latent=cue if world=='inferable' else diffuse
        q=np.zeros((2,D),np.float64)
        q[:,0]=.6
        q[:,1:4]=.64*latent
        q[:,4]=[.48,-.48]
        k=np.zeros((12,D),np.float64)
        m=2+(i%2)
        magnitudes=rng.uniform(.35,.44,m)
        pair_strength=rng.uniform(.13,.21,m)
        shared_avail=rng.uniform(.49,.58,m)
        k[:2*m,0]=np.tile(shared_avail,2)
        k[:2*m,1:4]=np.r_[magnitudes,-magnitudes][:,None]*direction
        k[:2*m,4]=np.r_[pair_strength,-pair_strength]
        k[2*m,0]=.67
        k[2*m+1:,0]=rng.uniform(.20,.35,11-2*m)
        # Candidate positional and source-irrelevant carrier variation is identical across worlds.
        k[:,5:8]=.3*cue
        rest=rng.normal(size=(12,4))
        rest/=np.linalg.norm(rest,axis=1,keepdims=True)
        k[:,8:]=rest*np.sqrt(1-np.sum(k[:,:8]**2,axis=1))[:,None]
        order=rng.permutation(12)
        queries.append(q)
        keys.append(k[order])
        if role=='held':
            target=np.zeros((2,12),dtype=bool)
            target[0,:m]=True
            target[1,m:2*m]=True
            target[:,2*m]=True
            labels.append(target[:,order])
    ids=tuple(seed*1000+i for i in range(start,start+count))
    panel=Unlabeled(role,ids,np.stack(keys),np.stack(queries))
    assert np.allclose(np.linalg.norm(panel.queries,axis=2),1,rtol=0,atol=1e-14)
    assert np.allclose(np.linalg.norm(panel.keys,axis=2),1,rtol=0,atol=1e-14)
    return panel,np.stack(labels) if role=='held' else None


def source_digest(data):
    return digest(wire([data.role,data.ids])+data.keys.astype('<f8',copy=False).tobytes()
                  +data.queries.astype('<f8',copy=False).tobytes())


def rejected(call):
    try:
        call()
    except ValueError:
        return True
    raise AssertionError('an inference or fitting boundary accepted the wrong role')


def arithmetic_fixture():
    # General real bilinear map checked independently with exact rational finite inputs.
    members=(F(-2),F(-1,3),F(0),F(3,7),F(2))
    how=0
    for center,delta,residual,bias in product(members,repeat=4):
        query0,query1=center+delta,center-delta
        left,right=query0-bias,-query1+bias
        e=center-bias
        assert left+right==2*delta and min(left,right)==delta-abs(e)
        assert (left>0 and right>0)==(delta>abs(e))
        # Shift the common estimator independently without using the second query.
        left2,right2=left-residual,right+residual
        assert left2+right2==left+right and min(left2,right2)==delta-abs(e-residual)
        how+=1
    return {'exact_rational_margin_invariance_and_minimum_cases':how,'wrong_direction_cannot_be_repaired':True}


def metric_rows(fields,keys,query,true_center,estimate,gold,original):
    out={name:[] for name in ('strict','direction','complete5','both_complete5','joint5','macro_ap',
                              'center_squared_error','worst_exclusive_residual_abs','shared_support_both_top5')}
    for v,k,q,c,h,g,o in zip(fields,keys,query,true_center,estimate,gold,original,strict=True):
        l,r=g[0]&~g[1],g[1]&~g[0]
        li,ri=np.flatnonzero(l),np.flatnonzero(r)
        sorted_=np.argsort(-v,axis=1,kind='stable')
        hit=np.take_along_axis(g,sorted_,axis=1)
        full=hit[:,:5].sum(axis=1)==g.sum(axis=1)
        ap=(hit*np.cumsum(hit,axis=1)/np.arange(1,13)).sum(axis=1)/g.sum(axis=1)
        vleft,vright=v
        left=vleft[li][:,None]-vleft[ri][None,:]
        right=vright[ri][None,:]-vright[li][:,None]
        residual=SCALE*(k @ (c-h))
        direction=SCALE*(k @ ((q[0]-q[1])/2))
        rg=residual[li,None]-residual[None,ri]
        dg=direction[li,None]-direction[None,ri]
        origd=o[0]-o[1]
        actual=v[0]-v[1]
        assert np.max(abs(actual-origd))<3e-13
        assert np.max(abs((left+right)/2-dg))<3e-13
        assert np.max(abs(np.minimum(left,right)-(dg-abs(rg))))<3e-13
        assert np.array_equal(left+right>0,dg>0)
        strict=bool(np.min(np.minimum(left,right))>0)
        correct=bool(np.min(dg)>0)
        assert not strict or correct
        commons=set(np.flatnonzero(g[0]&g[1]))
        cases={'strict':strict,'direction':correct,'complete5':float(full.mean()),'both_complete5':bool(full.all()),
               'joint5':strict and bool(full.all()),'macro_ap':float(ap.mean()),'center_squared_error':float(np.sum((c-h)**2)),
               'worst_exclusive_residual_abs':float(np.max(abs(rg))),
               'shared_support_both_top5':all(commons.issubset(set(r[:5])) for r in sorted_)}
        for name,value in cases.items():
            out[name].append(float(value))
    return {k:np.asarray(v,np.float64) for k,v in out.items()}


def predictions(data,estimators,gold,*,negative=False):
    query=data.queries[:,::-1].copy() if negative else data.queries
    truth=query.mean(axis=1)
    ordinary=np.stack([[SCALE*(keys @ row[0]),SCALE*(keys @ row[1])] for row,keys in zip(query,data.keys,strict=True)])
    result={}
    for arm in ARMS:
        fields,estimates=[],[]
        for i,(qs,k) in enumerate(zip(query,data.keys,strict=True)):
            estimate=estimators[arm] if arm!='paired_oracle_evaluation_only' else Estimate(
                arm,np.zeros(D),truth[i],np.zeros((D,D)))
            # Separate literal one-query calls. The estimated center is a function of keys alone.
            fields.append(np.stack((estimate.score(qs[0],k),estimate.score(qs[1],k))))
            before=estimate.center(k)
            after=estimate.center(k)
            assert np.array_equal(before.view(np.uint64),after.view(np.uint64))
            estimates.append(before)
        out=metric_rows(fields,data.keys,query,truth,estimates,gold,ordinary)
        if negative:
            assert not out['strict'].any() and not out['direction'].any()
        else:
            assert out['direction'].all()
            if arm=='paired_oracle_evaluation_only':
                assert out['strict'].all() and not out['center_squared_error'].any()
        result[arm]=out
    return result


def mean_records(results):
    return {a:{**{k:float(z.mean()) for k,z in values.items()},
               'center_rmse_euclidean':float(np.sqrt(values['center_squared_error'].mean()))}
            for a,values in results.items()}


def intervals(world):
    rng=np.random.Generator(np.random.PCG64(BSEED))
    s=rng.integers(len(SEEDS),size=(DRAWS,len(SEEDS)))
    h=rng.integers(ROLES['held'][1],size=(DRAWS,len(SEEDS),ROLES['held'][1]))
    compared={}
    for ref in ('frozen','global','donor_shuffle'):
        row={}
        for key in world[0]['conditional']:
            diff=np.stack([a['conditional'][key]-a[ref][key] for a in world])
            value=diff[s[:,:,None],h].mean(axis=(1,2))
            seeds=diff.mean(axis=1)
            row[key]={'point_difference':float(diff.mean()),'paired_nested_95':np.quantile(value,[.025,.975]).tolist(),
                      'seed_differences':seeds.tolist(),'favorable_seeds':int((seeds>0).sum())}
        compared['conditional_minus_'+ref]=row
    return compared


def arrange():
    source={}
    for world in WORLDS:
        cohort=[]
        for seed in SEEDS:
            (fit,g0),(tune,g1)=[generate(seed,world,r) for r in ('fit','tune')]
            assert g0 is g1 is None
            assert set(fit.ids).isdisjoint(tune.ids)
            p=donors(fit.ids)
            assert sorted(q.tobytes() for q in fit.queries.mean(axis=1))==sorted(
                          q.tobytes() for q in fit.queries.mean(axis=1)[p])
            checks={reg:tuning_mse(solve(fit,reg,'conditional'),tune) for reg in PENALTIES}
            cohort.append((fit,tune,checks))
        source[world]=cohort
    for (a,b,_),(c,d,_) in zip(*source.values(),strict=True):
        assert np.array_equal(a.keys,c.keys) and np.array_equal(b.keys,d.keys)
        assert np.array_equal(a.queries[:,:,4],c.queries[:,:,4])
    locked={}
    for world,roster in source.items():
        ranking={reg:float(np.mean([checks[reg] for _,_,checks in roster])) for reg in PENALTIES}
        optimum=min(PENALTIES,key=lambda d:(ranking[d],d))
        estimates=[]
        for fit,tune,_ in roster:
            a={kind:zero_or_global(fit,kind) for kind in ('frozen','global')}
            a['conditional']=solve(fit,optimum,'conditional')
            a['donor_shuffle']=solve(fit,optimum,'donor_shuffle')
            estimates.append(a)
        chosen={'penalty':optimum,'mean_tune_center_squared_error':{str(k):v for k,v in ranking.items()},
                'fit_tune_sources':[{'fit':source_digest(a),'tune':source_digest(b),
                                     'no_self_donor_permutation_sha256':digest(wire(donors(a.ids).tolist()))}
                                    for a,b,_ in roster],
                'models':[{k:fingerprint(v) for k,v in a.items()} for a in estimates],
                'support_labels_available_to_fitter':False,'held_source_generated':False}
        locked[world]=(estimates,chosen,digest(wire(chosen)))
    return source,locked


def run():
    assert digest(Path(__file__).with_name('PROSPECTIVE_E463.md').read_bytes())==PROTOCOL
    trace=arithmetic_fixture()
    source,locked=arrange()
    for x in locked.values():
        assert not x[1]['held_source_generated']
    report={}
    same_held=[]
    for world in WORLDS:
        models,seal,pin=locked[world]
        eval_,negative,held_ids,world_shapes=[],[],[],[]
        for i,seed in enumerate(SEEDS):
            data,gold=generate(seed,world,'held')
            f,t,_=source[world][i]
            assert set(data.ids).isdisjoint(f.ids+t.ids)
            assert rejected(lambda:solve(data,.01,'conditional'))
            assert rejected(lambda:models[i]['conditional'].score(data.queries[0],data.keys[0]))
            val=predictions(data,models[i],gold)
            neg=predictions(data,models[i],gold,negative=True)
            eval_.append(val)
            negative.append(neg)
            held_ids.append(source_digest(data))
            world_shapes.append((digest(data.keys.tobytes()),digest(gold.tobytes())))
        same_held.append(world_shapes)
        folded={a:{k:np.concatenate([x[a][k] for x in eval_]) for k in eval_[0][a]} for a in ARMS}
        negatives={a:{k:np.concatenate([x[a][k] for x in negative]) for k in negative[0][a]} for a in ARMS}
        stats=mean_records(folded)
        effects=intervals(eval_)
        report[world]={'held_components':len(next(iter(folded.values()))['strict']),'seed_rows':[mean_records(x) for x in eval_],
                       'source_holdout_sha256':held_ids,'training_selection_sha256':pin,'training_selection':seal,
                       'held':stats,'orientation_reversal':mean_records(negatives),'conditional_comparisons':effects}
    assert same_held[0]==same_held[1]
    primary=report['inferable']
    contrast=primary['conditional_comparisons']['conditional_minus_global']['strict']
    risk=primary['held']['conditional']['center_rmse_euclidean']/primary['held']['global']['center_rmse_euclidean']
    valid=contrast['point_difference']>=.20 and contrast['paired_nested_95'][0]>0 and contrast['favorable_seeds']>=4 and risk<=.40
    return {'study':'kam-e463-generated-inventory-center-v1','protocol_sha256':PROTOCOL,'source_seeds':list(SEEDS),
            'paired_nested_draws':DRAWS,'pcg64_seed':BSEED,'worlds':report,'exact_common_correction_controls':trace,
            'two_worlds_share_literal_held_inventories_and_support':True,'inference_single_query_only':True,
            'held_support_or_query_centers_not_used_for_fit_or_penalty':True,'native_data_opened':False,
            'wrong_direction_unrecoverable_in_every_arm':True,'inferable_center_rmse_ratio_vs_global':risk,
            'inferable_world_registered_success':bool(valid),'passed':True,
            'runtime':{'python':sys.version.split()[0],'numpy':np.__version__,'system':platform.system(),'arch':platform.machine()}}


if __name__=='__main__':
    print(wire(run()).decode().strip())
