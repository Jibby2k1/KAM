"""Paired bootstrap of complete groups across all frozen seeds."""
import math
import numpy as np


ARMS=('geometry','native_floor','stock_floor','combined')
COMPARE=(('geometry','native_floor'),('geometry','stock_floor'),('geometry','combined'),
         ('native_floor','combined'),('stock_floor','combined'))


def combine(rows):
    def gather(*keys):
        def field(r):
            for k in keys:r=r[k]
            return r
        return np.array([field(r) for r in rows],dtype=float)
    def count(k):return gather('counts',k)
    n=count('all')
    assert np.all(n==n[0]) and np.all(n>0)
    assert np.array_equal(n,count('hit')+count('miss'))
    assert np.array_equal(count('eligible'),count('native_floor')+count('meets_native'))
    assert np.all(count('stock_floor')<=count('eligible'))
    assert np.all(count('both_floors')<=np.minimum(count('native_floor'),count('stock_floor')))
    groups=n.shape[1]
    draws=np.random.default_rng(91371).multinomial(groups,np.full(groups,1./groups),4000)
    def stats(v,den=n):
        if not den.sum():return None
        total=draws@den.sum(0)
        good=total>0
        values=(draws[good]@v.sum(0))/total[good]
        return dict(mean=float(v.sum()/den.sum()),
               by_seed=[float(x.sum()/d.sum()) if d.sum() else None for x,d in zip(v,den)],
               interval=np.quantile(values,[.025,.975]).tolist() if good.any() else None,
               valid_draws=int(good.sum()))
    levels={k:{m:stats(gather('levels',k,m)) for m in ('token','event','brier')} for k in ARMS}
    for k in ARMS:levels[k]['ppl']=math.exp(levels[k]['token']['mean'])
    subsets={}
    for name in ('all','eligible','native_floor','stock_floor','meets_native'):
        den=count(name)
        hits=gather('parts',name,'hits')
        obs={k:stats(gather('parts',name,k),den) for k in ('mass_native','mass_stock','mass_learned')}
        comps={}
        for new,old in COMPARE:
            raw={k:gather('parts',name,old,k)-gather('parts',name,new,k)
                 for k in ('hit','miss','token','event')}
            assert np.max(abs(raw['token']-raw['hit']-raw['miss'])/n)<1e-10
            assert np.max(abs(raw['token']-raw['event'])/n)<1e-10
            result={k:stats(v,den) for k,v in raw.items()}
            result.update(hit_conditional=stats(raw['hit'],hits),miss_conditional=stats(raw['miss'],den-hits))
            comps[new+'_over_'+old]=result
        subsets[name]=dict(counts=den.sum(1).astype(int).tolist(),hit_counts=hits.sum(1).astype(int).tolist(),
            hit_fraction=stats(hits,den),share=stats(den),means=obs,comparisons=comps)
    flags={}
    for k in ('native_floor','stock_floor'):
        effect='geometry_over_'+k
        point=subsets['all']['comparisons'][effect]['token']
        flags[k]=min(point['by_seed'])>=.001 and point['interval'][0]>0
        for i,r in enumerate(rows):
            a=r['parts']['all']; b=r['parts'][k]
            for met in ('token','hit','miss'):
                assert np.max(abs(np.subtract(a[k][met],a['geometry'][met])-
                                  np.subtract(b[k][met],b['geometry'][met]))/n[i])<1e-10
    structure={}
    for key,den in [('meets_native',count('meets_native')),('projected',count('eligible'))]:
        def val(k):return gather('structure',key,k)
        assert np.array_equal(val('either_fail')+val('both_fail'),val('remembered_fail')+val('outside_fail'))
        structure[key]={k:stats(val(k),den) for k in ('deficit','outside_tv')}
        for k in ('remembered_fail','outside_fail','both_fail','either_fail'):
            structure[key][k]=dict(counts=val(k).sum(1).astype(int).tolist(),rate=stats(val(k),den))
        for k in ('deficit_max','outside_max'):structure[key][k]=float(val(k).max())
    err={k:max(r['errors'][k] for r in rows) for k in rows[0]['errors']}
    err['token_identity']=max(r['token_identity'] for r in rows)
    assert max(err.values())<1e-10 and all(r['reference_drift']<1e-9 and r['placeholder_rows']>0 for r in rows)
    err['reference_drift']=max(r['reference_drift'] for r in rows)
    diagnostics={k:dict(counts=count(k).sum(1).astype(int).tolist(),share=stats(count(k)))
        for k in ('robust_native','robust_stock','both_floors','stock_below_native')}
    return dict(groups=groups,targets=int(n[0].sum()),levels=levels,sites=subsets,
                structural=structure,checks=err,diagnostics=diagnostics,material=flags)
