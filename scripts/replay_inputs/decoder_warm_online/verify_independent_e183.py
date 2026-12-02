"""Regrade sealed E183 weights from the original fit and held source commitments."""
import numpy as np
import torch

from run_e183 import PLAN, RCP, N, SEEDS, RIDGE, inputs, features, old, prior, need, digest, load, save

METRICS=('early_post_switch_expected_nll','late_retained_expected_nll','all_expected_nll','all_sampled_nll',
         'all_expected_tie_averaged_accuracy','early_post_switch_expected_accuracy','late_retained_expected_accuracy')


def independent_emissions(panel):
    probability=np.empty((len(panel.states),old.STEPS,N))
    for j, (states, early, late, switch) in enumerate(zip(panel.states,panel.first_map,panel.second_map,panel.switches)):
        for t,source in enumerate(states[:-1]):
            permutation=late if switch>=0 and t>=switch else early
            probability[j,t,:]=panel.spec['noise']/N
            probability[j,t,permutation[source]]+=1-panel.spec['noise']
    return probability


def probabilities(stock,z=None,W=None):
    logs=stock.astype(np.float64)
    if z is not None:
        logs=logs+np.einsum('...f,fc->...c',z,W)
    e=np.exp(logs-logs.max(axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)


def metrics(p,y,panel):
    risk=-np.sum(y*np.log(p),axis=-1)
    winners=np.abs(p-p.max(axis=-1,keepdims=True))<=1e-14
    accuracy=np.sum(y*winners,axis=-1)/winners.sum(axis=-1)
    early_nll,late_nll,early_acc,late_acc=[],[],[],[]
    for row,switch in enumerate(panel.switches):
        if switch<0:
            late_nll.append(risk[row,-16:].mean()); late_acc.append(accuracy[row,-16:].mean())
        else:
            early_nll.append(risk[row,switch:switch+16].mean()); early_acc.append(accuracy[row,switch:switch+16].mean())
    sampled=[]
    for ep,path in zip(p,panel.states):
        sampled.append(-np.log(ep[np.arange(old.STEPS),path[1:]]).mean())
    columns=(early_nll,late_nll,risk.mean(axis=-1),sampled,accuracy.mean(axis=-1),early_acc,late_acc)
    return {key:np.array(v) for key,v in zip(METRICS,columns)}


def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    fit_file=RCP/'fit-development-qualification.json'
    held_file=RCP/'held-outcome.json'
    weight_file=RCP/'private-fits.json'
    fit,held,weights=load(fit_file),load(held_file),load(weight_file)
    pins,bases=inputs()
    need(pins==fit['input_pins']==held['input_pins'] and digest(weight_file)==fit['fit_params_sha256']==held['fit_params_sha256'],
         'sealed source or parameters differ')
    before=old.episode(PLAN['fit']); test=old.episode(PLAN['held'])
    n=held['complete_panel']['episodes']
    need(prior.ids(before)==fit['fit_episode_ids_private'] and len(test.states)==n==128,
         'fit identity or held count differs')
    from hashlib import sha256
    need(sha256(''.join(prior.ids(test)).encode()).hexdigest()==held['held_set_sha256'], 'held identity differs')
    y=independent_emissions(before)
    fit_encoding=features(before,bases)
    certs={}
    for seed,item in fit_encoding.items():
        certs[seed]={}
        for arm,z in (('route',item['route']),('dense',item['dense'])):
            W=np.array(weights[seed][arm]); pr=probabilities(item['stock'],z,W)
            gradient=np.einsum('etf,etc->fc',z,pr-y)/np.prod(z.shape[:2])+RIDGE*W
            g=float(np.linalg.norm(gradient)); bound=g*g/(2*RIDGE)
            objective=float(np.mean(-np.sum(y*np.log(pr),axis=-1))+.5*RIDGE*np.sum(W**2))
            locked=fit['optimization_certificates'][seed][arm]
            need(g<=PLAN['gradient_norm_limit'] and bound<=PLAN['objective_suboptimality_limit']
                 and abs(g-locked['gradient_l2'])<=2e-15 and abs(objective-locked['objective_fit'])<=1e-13,
                 'independent residual changed certification')
            certs[seed][arm]={'gradient_l2':g,'suboptimality_bound':bound,'objective':objective}
    target=independent_emissions(test)
    encoded=features(test,bases)
    table={name:[] for name in ('frozen','route','dense','exact-count')}
    bayes=metrics(old.exact_bayes(test),target,test)
    for seed,item in encoded.items():
        table['frozen'].append(metrics(probabilities(item['stock']),target,test))
        table['exact-count'].append(bayes)
        for arm in ('route','dense'):
            table[arm].append(metrics(probabilities(item['stock'],item[arm],np.asarray(weights[seed][arm])),target,test))
    matrix={a:{m:np.stack([ep[m] for ep in rows]) for m in METRICS} for a,rows in table.items()}
    rng=np.random.default_rng(PLAN['bootstrap_seed'])
    draws={}
    for m in METRICS:
        count=matrix['frozen'][m].shape[1]
        draws[m]=rng.integers(count,size=(PLAN['bootstrap_draws'],count))
    max_error=0.0
    for arm,values in matrix.items():
        for m,x in values.items():
            max_error=max(max_error,abs(float(x.mean())-held['expected_metrics'][arm][m]))
    for named,tests in held['paired_contrasts'].items():
        a,b=named.split(' minus ')
        for m,locked in tests.items():
            paired=matrix[a][m]-matrix[b][m]
            sampled=paired[:,draws[m]].mean(axis=(0,2))
            ci=np.percentile(sampled,[2.5,97.5])
            means=paired.mean(axis=1)
            max_error=max(max_error,abs(float(paired.mean())-locked['delta']),
                          float(np.max(np.abs(ci-locked['ci95']))),float(np.max(np.abs(means-locked['checkpoint_deltas']))))
            need(int(sum(means>0))==locked['positive_checkpoints'] and int(sum(means<0))==locked['negative_checkpoints'],
                 'per-checkpoint direction changed')
    need(max_error<=2e-12,'independent held paired grade differs')
    result={'fit_dev_sha256':digest(fit_file),'held_sha256':digest(held_file),'frozen_weights_sha256':digest(weight_file),
            'same_fitted_weights_no_refit':True,'gradient_readback':certs,'max_held_metric_delta_abs':max_error,
            'held_metrics_and_intervals_verified':len(held['paired_contrasts'])*len(METRICS),'held_episodes':n}
    print(save('independent-readback.json',result))


if __name__=='__main__':
    run()
