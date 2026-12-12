"""Aggregate complete paired host/date draws of the projection comparison."""
import math
import numpy as np

PAIRS=(('geometry','projected'),('projected','combined'),('geometry','combined'))


def combine(rows):
    def col(k):
        return np.array([s['totals'][k] for s in rows])
    n=col('all')
    eligible=col('eligible')
    assert np.array_equal(n,col('hit')+col('miss')) and np.all(n==n[0]) and np.all(n>0)
    assert np.all(eligible==eligible[0]) and 0<eligible.sum()<=n.sum()
    groups=n.shape[1]
    draws=np.random.default_rng(91371).multinomial(groups,np.full(groups,1./groups),4000)
    def stats(v,d=n):
        num=draws@v.sum(0)
        den=draws@d.sum(0)
        active=den>0
        point=v.sum()/d.sum() if d.sum()>0 else None
        return dict(mean=point,by_seed=[float(x.sum()/w.sum()) if w.sum()>0 else None for x,w in zip(v,d)],
                    interval=np.quantile(num[active]/den[active],[.025,.975]).tolist() if active.any() else None,
                    draws=int(active.sum()))
    metrics=('token','event','conditional')
    levels={}
    for arm in ('geometry','projected','combined'):
        levels[arm]={k:stats(col(arm+'_'+k)) for k in metrics}
        levels[arm]['ppl']=math.exp(levels[arm]['token']['mean'])
        for k in metrics:
            label=arm+'_'+k
            assert np.max(abs(col(label)-col(label+'_hit')-col(label+'_miss'))/n)<1e-10
    checks={}
    def gain(new,old,metric):
        return col(old+'_'+metric)-col(new+'_'+metric)
    for new,old in PAIRS:
        paired={}
        for suffix in ('','_hit','_miss'):
            values={k:gain(new,old,k+suffix) for k in metrics}
            assert np.max(abs(values['token']-values['event']-values['conditional'])/n)<1e-10
            for k,v in values.items():
                paired[k+suffix]=stats(v)
                if suffix:paired[k+suffix+'_within']=stats(v,col(suffix[1:]))
        point=paired['token']
        paired['material']=min(point['by_seed'])>=.001 and point['interval'][0]>0
        checks[new+'_over_'+old]=paired
    saved=stats(gain('projected','combined','token'),gain('geometry','combined','token'))
    distances={k:stats(col(k),eligible) for k in
               ('tv','forward_kl','retained','outside_tv','tv_gt','kl_gt','outside_gt')}
    counts={k:col(k).sum(1).astype(int).tolist() for k in ('all','eligible','hit','miss','tv_gt','kl_gt','outside_gt')}
    residuals={k:max(r['errors'][k] for r in rows) for k in rows[0]['errors']}
    assert max(residuals.values())<1e-10 and min(r['placeholder_rows'] for r in rows)>0
    residuals['drift']=max(r['drift'] for r in rows)
    assert residuals['drift']<1e-9
    return dict(groups=groups,counts=counts,levels=levels,comparisons=checks,retained_gain=saved,
                distances=distances,checks=residuals)
