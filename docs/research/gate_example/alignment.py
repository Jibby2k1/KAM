"""Secondary diagnostic of already fixed predictions on a shared mixture segment."""
import numpy as np

def directions(rows,preds):
    ref=preds['raw.learned']
    y=ref['prob']
    def total(v):return np.bincount(rows['host'],weights=v).tolist()
    out={}
    for name,law in preds.items():
        if not name.startswith('raw.') or 'gate' not in law:continue
        delta=law['gate']-ref['gate']
        v=delta*(rows['copy']-rows['p'])/y
        q=law['prob']
        assert (v>-1).all() and (q>0).all() and np.isfinite(v).all()
        np.testing.assert_allclose(np.log1p(v),np.log(q)-np.log(y),atol=1.e-9,rtol=0.)
        cost=v-np.log1p(v)
        end=v/(1.+v)
        assert min(cost)>-1.e-13 and min(np.log1p(v)-end)>-1.e-13
        out[name]=dict(start=total(v),end=total(end),cost=total(cost),
            gain=total(np.log1p(v)),half=total(np.log1p(.5*v)))
    return out
