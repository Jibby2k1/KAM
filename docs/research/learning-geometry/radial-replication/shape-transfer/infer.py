"""Transfer of reciprocal chord interpolation. See STATS.md."""
import csv
import hashlib
import io
from pathlib import Path
import sys

import numpy as np

if not __debug__:
    raise RuntimeError('Enable assertions.')

MAPS = ('aligned','conjugate')
N = 50000
EPS = 1e-10
SEED = 51977
KEYS = [(m,k) for m in MAPS for k in
        ('reader_reduction','project_reduction','abs_even_error','full_minus_slope')]
KEYS += [('difference','C_full'),('difference','C_s')]
CHANNELS = ('slope','even','plus','half','linear_error','quad_error','linear_abs','quad_abs')


def groups():
    f = Path(__file__).resolve().parent.parent/'xpieceheadtransfer-v1/intake/fresh-group.npy'
    b = f.read_bytes()
    assert hashlib.sha256(b).hexdigest()=='b467a6cefa6ae752823f261acbf7e99d97a9ee0393dcef7e4746273c366338fe'
    g = np.load(io.BytesIO(b),allow_pickle=False)
    assert g.shape==(1024,) and np.array_equal(np.unique(g),np.arange(166))
    return g


def prepare(loss,derivative,displacement):
    n = loss.shape[-1]
    assert loss.shape==(6,4,2,2,2,2,4,n)
    assert derivative.shape==displacement.shape==loss[...,0,:].shape
    for a in (loss,derivative,displacement):
        assert np.isfinite(a).all() and a.dtype==np.float64
    assert loss.min()>=0 and displacement.min()>=0
    np.testing.assert_array_equal(loss[...,0,0,:],loss[...,1,0,:])
    plus,half,minus = np.moveaxis(loss[...,:1,:]-loss[...,1:,:],-2,0)
    s = -derivative
    e = (plus+minus)/2
    linear = s/2-half
    quad = linear+e/4
    return np.stack([s,e,plus,half,linear,quad,abs(linear),abs(quad)],axis=-2)


def reduction(numerator,denominator):
    q = np.full_like(numerator,np.nan)
    np.divide(numerator,denominator,out=q,where=denominator>EPS)
    return 1-q


def stats(x):
    """Batch x fit pair x reader x map x channel, project means already taken."""
    assert x.ndim==5 and x.shape[2:]==(2,2,8)
    s,e,full,half,lin,quad,pl,pq = np.moveaxis(x,-1,0)
    def cancel(v):
        return reduction(abs(v.sum(2)).mean(1),abs(v).sum(2).mean(1))
    def mae(v):
        return abs(v).mean((1,2))
    out = dict(C_s=cancel(s),C_se=cancel(s+e),C_full=cancel(full),
               reader_linear_mae=mae(lin),reader_quad_mae=mae(quad),
               project_linear_mae=mae(pl),project_quad_mae=mae(pq))
    for k in ('reader','project'):
        out[k+'_reduction'] = reduction(out[k+'_quad_mae'],out[k+'_linear_mae'])
    out['abs_even_error'] = abs(out['C_full']-out['C_se'])
    out['full_minus_slope'] = out['C_full']-out['C_s']
    return out


def effects(x):
    values = stats(x)
    def select(m,k):
        v = values[k]
        return v[:,0]-v[:,1] if m=='difference' else v[:,MAPS.index(m)]
    return np.stack([select(*key) for key in KEYS],axis=1)


def bootstrap(data,group,n=N,chunk=128):
    k = len(np.unique(group))
    assert group.shape==(data.shape[-1],)
    np.testing.assert_array_equal(np.unique(group),np.arange(k))
    sizes = np.bincount(group)
    order = np.argsort(group,kind='stable')
    start = np.r_[0,np.cumsum(sizes[:-1])]
    totals = np.add.reduceat(np.take(data,order,axis=-1),start,axis=-1)
    flat = totals.reshape(-1,k)
    rng = np.random.Generator(np.random.PCG64(SEED))
    s = rng.integers(6,size=(n,6),dtype=np.int64)
    o = rng.integers(4,size=(n,4),dtype=np.int64)
    result = np.empty((n,len(KEYS)))
    for i in range(0,n,chunk):
        b = min(chunk,n-i)
        ids = rng.integers(k,size=(b,k),dtype=np.int64)
        ids += k*np.arange(b)[:,None]
        counts = np.bincount(ids.ravel(),minlength=b*k).reshape(b,k)
        w = counts/(counts@sizes)[:,None]
        avg = (w@flat.T).reshape(b,*data.shape[:-1])
        chosen = avg[np.arange(b)[:,None,None],s[i:i+b,:,None],o[i:i+b,None,:]]
        result[i:i+b] = effects(chosen.reshape(b,96,2,2,8))
    return result


def value(v):
    return None if np.isnan(v) else float(v)


def tables(loss,derivative,displacement,group,n=N):
    data = prepare(loss,derivative,displacement)
    avg = data.mean(-1)
    pooled = avg.reshape(1,96,2,2,8)
    estimate = effects(pooled)[0]
    sample = bootstrap(data,group,n)
    tests,summary,fits = [],[],[]
    tail = .025/len(KEYS)
    for j,(m,k) in enumerate(KEYS):
        missing = int(np.isnan(sample[:,j]).sum())
        assert not np.isinf(sample[:,j]).any() and not np.isinf(estimate[j])
        lo,hi = (None,None) if missing or np.isnan(estimate[j]) else np.quantile(
            sample[:,j],[tail,1-tail],method='linear')
        tests.append(dict(map=m,metric=k,estimate=value(estimate[j]),lo=lo,hi=hi,
                          draws=n,undefined_draws=missing))
    def summarize(x,width,arch):
        fields = stats(x)
        for i,m in enumerate(MAPS):
            row = dict(map=m,width=width,arch=arch,n=x.shape[1])
            row.update({k:value(v[0,i]) for k,v in fields.items()})
            summary.append(row)
    summarize(pooled,'all','all')
    msd = displacement.mean(-1)
    for wi,width in enumerate((192,384)):
        for ai,arch in enumerate(('dot','radial')):
            block = avg[:,:,wi,ai]
            summarize(block.reshape(1,24,2,2,8),width,arch)
            for s,o,m in np.ndindex(6,4,2):
                row = dict(map=MAPS[m],width=width,arch=arch,seed=50111+s,order=o)
                for r,reader in enumerate(('cc','cs')):
                    v = block[s,o,r,m]
                    row.update({reader+'_'+k:x for k,x in zip(CHANNELS,v)})
                    row[reader+'_msd'] = msd[s,o,wi,ai,r,m]
                fits.append(row)
    return dict(tests=tests,summary=summary,fits=fits)


def self_test():
    # Exact quadratic under unrelated, nonuniform call sizes.
    rng = np.random.default_rng(59)
    g = np.array([1,0,3,0,3,1,0,2,3,3,0,3])
    shape = (6,4,2,2,2,2,len(g))
    s = rng.uniform(-.25,.25,size=shape)
    e = rng.uniform(.01,.15,size=shape)
    base = np.full(shape,3.)
    loss = np.stack([base,base-s-e,base-.5*s-.25*e,base+s-e],axis=-2)
    result = tables(loss,-s,e,g,53)
    assert len(result['tests'])==10 and len(result['fits'])==192 and len(result['summary'])==10
    for r in result['summary']:
        np.testing.assert_allclose([r['reader_reduction'],r['project_reduction'],r['abs_even_error']],
                                   [1.,1.,0.],atol=1e-12,rtol=0)
    # Opposite project residuals cancel only inside the fitted-reader average.
    loss[...,2,:] += np.tile([-.05,.05],6)
    data = prepare(loss,-s,e)
    test = stats(data.mean(-1).reshape(1,96,2,2,8))
    assert (test['reader_quad_mae']<1e-12).all()
    np.testing.assert_allclose(test['project_quad_mae'],.05,atol=1e-13,rtol=0)
    assert (test['project_reduction']<.9).all()
    assert np.isnan(effects(np.zeros((1,96,2,2,8)))).all()
    n = 39
    r = np.random.default_rng(51977)
    starts,orders,calls = [r.integers(k,size=(n,k)) for k in (6,4,4)]
    direct = []
    for a,b,c in zip(starts,orders,calls):
        projects = np.concatenate([np.flatnonzero(g==j) for j in c])
        selected = np.take(np.take(np.take(data,a,0),b,1),projects,-1)
        direct.append(effects(selected.mean(-1).reshape(1,96,2,2,8))[0])
    for k in (1,11,n):
        np.testing.assert_allclose(bootstrap(data,g,n,k),direct,rtol=0,atol=1e-12)
    print('Exact quadratic, project vs reader averaging, zero denominators and direct sampled projects passed.')


if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use --self-test or no arguments.')
    else:
        from replay import verified
        loss,derivative,displacement = verified()
        assert loss.shape[-1]==1024
        for name,rows in tables(loss,derivative,displacement,groups()).items():
            with open(name+'.csv','w',newline='') as f:
                writer = csv.DictWriter(f,fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
