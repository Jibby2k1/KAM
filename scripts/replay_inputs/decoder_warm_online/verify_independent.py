"""Regrade E185's sealed results with an independent explicit episode-head update."""
import numpy as np
import torch

from run_e185 import (PLAN, RCP, PREV, R, N, SEEDS, BRANCHES, digest, inputs, load, need,
                      old, save, earlier, prior, sha256)
from verify_independent_e183 import independent_emissions, metrics, probabilities, METRICS


def grade_online(arm,branch,init,panel):
    x=np.moveaxis(arm[branch],1,0)
    stock=np.moveaxis(arm['stock'],1,0).astype(np.float64)
    labels=panel.states[:,1:].T
    W=np.tile(init[None,:,:],(x.shape[1],1,1))
    p=np.empty_like(stock)
    for time,(z,b) in enumerate(zip(x,stock)):
        correction=np.matmul(z[:,None,:],W)[:,0]
        p[time]=probabilities(b+correction)
        observed=np.eye(N)[labels[time]]-p[time]
        denom=np.sum(z**2,axis=1)
        grad=np.matmul(z[:,:,None],observed[:,None,:])/denom[:,None,None]
        W=PLAN['decay']*W+PLAN['update_rate']*grad
    return np.moveaxis(p,0,1)


def run():
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    p=RCP/'held-outcome.json';h=load(p); q=RCP/'pre-held-qualification.json'
    source,bases,weights=inputs()
    need(h['input_pins']==source and digest(q)==h['preheld_sha256'],'E185 held source commitment differs')
    panel=old.episode(PLAN['held']); ids=prior.ids(panel)
    need(sha256(''.join(ids).encode()).hexdigest()==h['held_episode_hash'],'held epoch differs')
    encoding=earlier.features(panel,bases)
    probability={}
    for seed,arm in encoding.items():
        probability[seed]={'stock-frozen':probabilities(arm['stock'])}
        for branch in BRANCHES:
            init=weights[seed][branch]
            probability[seed][branch+'-initialized-frozen']=probabilities(arm['stock'],arm[branch],init)
            probability[seed][branch+'-zero']=grade_online(arm,branch,np.zeros((R,N)),panel)
            probability[seed][branch+'-warm']=grade_online(arm,branch,init,panel)
    target=independent_emissions(panel)
    count=metrics(old.exact_bayes(panel),target,panel)
    by_arm={name:[] for name in h['means']}
    for prediction in probability.values():
        by_arm['exact-count'].append(count)
        for name,values in prediction.items():
            by_arm[name].append(metrics(values,target,panel))
    matrix={a:{m:np.stack([ep[m] for ep in rows]) for m in METRICS} for a,rows in by_arm.items()}
    rng=np.random.default_rng(PLAN['bootstrap_seed']); draws={}
    for key in METRICS:
        m=matrix['stock-frozen'][key].shape[1]
        draws[key]=rng.integers(m,size=(PLAN['bootstrap_draws'],m))
    maximum=max(abs(float(x.mean())-h['means'][a][m]) for a,rows in matrix.items() for m,x in rows.items())
    for name,cols in h['paired_contrasts'].items():
        for key,result in cols.items():
            if name=='gap interaction':
                values=(matrix['route-warm'][key]-matrix['route-zero'][key])-(matrix['dense-warm'][key]-matrix['dense-zero'][key])
            else:
                a,b=name.split(' minus '); values=matrix[a][key]-matrix[b][key]
            sample=values[:,draws[key]].mean(axis=(0,2))
            ci=np.percentile(sample,[2.5,97.5]); directions=values.mean(axis=1)
            maximum=max(maximum,abs(float(values.mean())-result['delta']),float(np.max(np.abs(ci-result['ci95']))),
                        float(np.max(np.abs(directions-result['per_checkpoint']))))
            # A change of reduction order can only affect signs at exact-zero roundoff.
            need(int(sum(directions>0))==result['positive'] and int(sum(directions<0))==result['negative'],'paired direction differs')
    need(maximum<=2e-12,'independent certificate comparison differs')
    result={'held_receipt_sha256':digest(p),'preheld_receipt_sha256':digest(q),'held_episodes':len(ids),
            'same_exact_frozen_initialization':True,'no_refitting':True,'paired_metrics_verified':len(h['paired_contrasts'])*len(METRICS),
            'max_absolute_aggregate_difference':maximum}
    print(save('independent-readback.json',result))


if __name__=='__main__':
    run()
