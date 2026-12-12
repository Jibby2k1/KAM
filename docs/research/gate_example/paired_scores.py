"""Direct token scores and two crossed interventions."""
import numpy as np
from scipy.special import expit
import matched_gate as fit


def score(tape, params, extra=None, mask=None):
    x = fit._design(tape, params['stats'])
    all_rows = np.ones(len(x), dtype=bool)
    subset = all_rows if mask is None else mask
    models = fit.predict(tape,params)
    for law,gate,name in [('lower','convex','lower_at_convex'), ('convex','lower','convex_at_lower')]:
        models[name]=fit._observation(tape,x,law,params['heads'][gate])
        np.testing.assert_allclose(models[name]['mass'], models[gate]['mass'],atol=1.e-14,rtol=0.)
    if extra:
        models.update(extra)
    hosts, ids = np.unique(tape['host'][subset], return_inverse=True)
    ids = ids.reshape(-1)
    n = len(hosts)
    def total(arr):
        return np.bincount(ids, weights=arr[subset], minlength=n)
    hit=tape['hit']
    ok=tape['valid']
    counts={k:total(v).astype(int).tolist() for k,v in [('all',all_rows),('hit',hit),('miss',~hit),('valid',ok)]}
    assert min(counts['all'])>0
    losses={}
    cal={}
    for arm,out in models.items():
        mass=out['mass']
        prob=out['prob']
        event=np.where(hit,mass,1.-mass)
        assert (prob>0).all() and (event>0).all() and (prob<=event+2e-12).all()
        lt=-np.log(prob)
        le=-np.log(event)
        lc=-np.log(prob/event)
        np.testing.assert_allclose(lt,le+lc,rtol=0.,atol=1e-11)
        scores=dict(token=lt, event=le, conditional=lc, hit=hit*lt, miss=(~hit)*lt,
                    hit_cond=hit*lc, miss_cond=(~hit)*lc, brier=(mass-hit)**2,
                    mass=mass, below=ok&(mass<tape['b']-1e-6))
        if arm in fit.FITTED:
            head=params['heads'][arm]
            delta=x@head['beta']
            z,lo,hi=fit._lines(tape,arm)
            t=np.where(ok,z,0.)+head['strength']*np.clip(delta,-8.,8.)
            g=expit(t)
            r=np.divide(g*hi,prob)
            np.testing.assert_allclose((expit(-t)*lo+g*hi)[ok],prob[ok],atol=2e-12,rtol=0.)
            curv=g*(1-g)-r*(1-r)
            scores.update(negative=ok&(curv < -1.e-12), observed=ok*curv, gate=ok*g,
                          squared=ok*(g-r)**2, clipped=ok*(abs(delta)>8))
        losses[arm]={k:total(v).tolist() for k,v in scores.items()}
        bins=np.clip((mass[subset]*10).astype(int),0,9)
        cal[arm]=np.stack([np.bincount(bins,weights=v[subset],minlength=10)
                           for v in (all_rows,mass,hit)],1).tolist()
    for a,b in [('lower','free'),('combined','free'),('lower_at_convex','free')]:
        np.testing.assert_allclose(losses[a]['conditional'],losses[b]['conditional'],atol=1.e-8,rtol=0.)
    for a in losses:
        np.testing.assert_allclose(losses[a]['miss_cond'],losses['native']['miss_cond'],atol=1.e-8,rtol=0.)
    return dict(hosts=hosts.tolist(),counts=counts,losses=losses,calibration=cal)
