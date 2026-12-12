"""Grouped estimates at fixed donor assignment and frozen checkpoints."""
import math
import numpy as np

CONTROLS=('zero','reverse','sham')

def combine(runs):
    assert all(all(r['counts'][k]==v for k,v in runs[0]['counts'].items() if k!='assigned') and r['placeholder_rows']>0 for r in runs)
    c={k:np.array(v) for k,v in runs[0]['counts'].items()}
    n=c['all']
    assert (n>0).all() and np.array_equal(n,c['hit']+c['miss'])
    assert np.array_equal(c['eligible'],c['eligible_hit']+c['eligible_miss'])
    assigned=np.array([r['counts']['assigned'] for r in runs])
    assert np.all(assigned<=c['eligible'])
    c['assigned']=assigned.mean(0)
    assert max(max(r['binary_error'],r['support_error']) for r in runs)<1e-10
    assert max(r['drift'] for r in runs)<1e-9
    draw=np.random.default_rng(91371).multinomial(len(n),np.full(len(n),1./len(n)),4000)
    def estimate(values,den=n):
        if not den.sum():return None
        denom=draw@den
        keep=denom>0
        boot=(draw[keep]@values.mean(0))/denom[keep]
        return dict(mean=float(values.mean(0).sum()/den.sum()),by_seed=(values.sum(1)/den.sum()).tolist(),
                    interval=np.quantile(boot,[.025,.975]).tolist(),draws=int(keep.sum()))
    terms={}
    for key in CONTROLS:
        summary={}
        raw={}
        for name in c:
            block={t:np.array([r['terms'][key][name][t] for r in runs]) for t in ('gain','alignment','kl')}
            assert np.max(abs(block['alignment']-block['kl']-block['gain'])/n)<1e-10
            raw[name]=block
            summary[name]={k:estimate(v,c[name]) for k,v in block.items()}
            if name=='assigned':
                for k,v in block.items():
                    if summary[name][k] is not None:
                        summary[name][k]['by_seed']=[float(a.sum()/b.sum()) if b.sum() else None for a,b in zip(v,assigned)]
            if name in ('hit','miss'):
                summary[name+'_per_total']={k:estimate(v) for k,v in block.items()}
        for t in ('gain','alignment','kl'):
            assert np.max(abs(raw['all'][t]-raw['hit'][t]-raw['miss'][t])/n)<1e-10
            assert np.max(abs(raw['all'][t]-raw['eligible'][t])/n)<1e-10
        diff=np.array([np.subtract(r['losses'][key]['token'],r['losses']['gap']['token']) for r in runs])
        assert np.max(abs(diff-raw['all']['gain'])/n)<1e-10
        point=summary['all']['gain']
        summary['consistent']=min(point['by_seed'])>0 and point['interval'][0]>0
        terms[key]=summary
    concentration={k:estimate(np.array([r['concentration'][k] for r in runs]),c['eligible'])
                   for k in ('gap','kl','tilt','bound')}
    levels={}
    for arm in ('gap',*CONTROLS):
        levels[arm]={k:estimate(np.array([r['losses'][arm][k] for r in runs]))['mean'] for k in ('token','event')}
        levels[arm]['ppl']=math.exp(levels[arm]['token'])
        levels[arm]['clipped']=[r['clipped'][arm] for r in runs]
    return dict(groups=len(n),counts={k:int(v.sum()) for k,v in c.items() if k!='assigned'},assigned=assigned.sum(1).tolist(),levels=levels,
            gap_over=terms,concentration=concentration,max_drift=max(r['drift'] for r in runs),
            max_binary_error=max(r['binary_error'] for r in runs),max_support_error=max(r['support_error'] for r in runs))
