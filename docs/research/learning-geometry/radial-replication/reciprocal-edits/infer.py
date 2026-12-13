"""Reciprocal changes at paired-fit resolution. See PLAN.md for estimands."""
import csv
import sys
import numpy as np

if not __debug__:
    raise RuntimeError('Assertions required.')

WIDTHS = (192,384)
ARCHS = ('dot','radial')
READERS = ('CC','CS')
MAPS = ('aligned','conjugate')
T = np.array([1.,.5,-1.])
EPS = 1e-10
N = 50000
SEED = 51277
KEYS = [(m,t,k) for m in (*MAPS,'difference') for t in ('slope','1','0.5','-1')
        for k in ('opposition','cancellation','fidelity') if t!='slope' or k!='fidelity']


def prepare(loss,derivative,displacement):
    assert loss.shape==(6,4,2,2,2,2,4,loss.shape[-1]) and loss.shape[-1]>0
    assert derivative.shape==displacement.shape==loss[...,0,:].shape
    for a in (loss,derivative,displacement):
        assert np.isfinite(a).all() and a.dtype==np.float64
    assert loss.min()>=0 and displacement.min()>=0
    np.testing.assert_array_equal(loss[...,0,0,:],loss[...,1,0,:])
    # Channels: unit gain slope, measured gains at +1, +.5 and -1.
    return np.concatenate([-derivative[...,None,:],loss[...,:1,:]-loss[...,1:,:]],axis=-2)


def reproduce(loss,rows):
    pending = set(np.ndindex(6,4,2,2,2,2))
    reference = loss[...,0,:2,:].mean(-1)
    for r in rows:
        if r['intervention'] not in ('identity','aligned'):
            continue
        s,o = int(r['start']),int(r['order'])
        assert int(r['seed'])==50111+s
        key = (s,o,WIDTHS.index(int(r['width'])),ARCHS.index(r['arch']),
               READERS.index(r['recipient']),int(r['intervention']=='aligned'))
        pending.remove(key)
        np.testing.assert_allclose(reference[key],float(r['cal']),rtol=0,atol=1e-10)
    assert not pending


def opposite(a,b):
    return ((a>EPS)&(b< -EPS))|((a< -EPS)&(b>EPS))


def stats(x):
    """Batch x paired fit x reader x map x channel -> batch x 33."""
    assert x.ndim==5 and x.shape[2:]==(2,2,4)
    a,b = x[:,:,0],x[:,:,1]
    total = (abs(a)+abs(b)).mean(1)
    def remaining(amount,denom):
        share = np.full_like(amount,np.nan)
        np.divide(amount,denom,out=share,where=denom>EPS)
        return 1-share
    opposition = opposite(a,b).mean(1)
    cancellation = remaining(abs(a+b).mean(1),total)
    error = abs(x[...,1:]-x[...,:1]*T).sum(2).mean(1)
    fidelity = remaining(error,total[...,1:])
    slope = np.stack([opposition[...,0],cancellation[...,0]],axis=-1)
    observed = np.stack([opposition[...,1:],cancellation[...,1:],fidelity],axis=-1)
    both = np.concatenate([slope,observed.reshape(len(x),2,9)],axis=-1)
    return np.concatenate([both[:,0],both[:,1],both[:,0]-both[:,1]],axis=1)


def draws(delta,n=N,chunk=250):
    rng = np.random.Generator(np.random.PCG64(SEED))
    s = rng.integers(6,size=(n,6),dtype=np.int64)
    o = rng.integers(4,size=(n,4),dtype=np.int64)
    docs = delta.shape[-1]
    flat = delta.reshape(-1,docs)
    out = np.empty((n,33))
    for i in range(0,n,chunk):
        k = min(chunk,n-i)
        ids = rng.integers(docs,size=(k,docs),dtype=np.int64)
        ids += docs*np.arange(k)[:,None]
        counts = np.bincount(ids.ravel(),minlength=k*docs).reshape(k,docs)
        avg = (counts.astype(float)@flat.T/docs).reshape(k,*delta.shape[:-1])
        sampled = avg[np.arange(k)[:,None,None],s[i:i+k,:,None],o[i:i+k,None,:]]
        out[i:i+k] = stats(sampled.reshape(k,96,2,2,4))
    return out


def tests(delta,n=N):
    point = stats(delta.mean(-1).reshape(1,96,2,2,4))[0]
    sample = draws(delta,n)
    q = .025/33
    result = []
    for j,(m,t,key) in enumerate(KEYS):
        missing = int(np.isnan(sample[:,j]).sum())
        assert not np.isinf(sample[:,j]).any()
        value = None if np.isnan(point[j]) else point[j]
        lo,hi = (None,None) if missing or value is None else np.quantile(
            sample[:,j],[q,1-q],method='linear')
        result.append(dict(map=m,step=t,metric=key,estimate=value,lo=lo,hi=hi,
                           draws=n,undefined_draws=missing))
    return result


def tables(loss,derivative,displacement,n=N):
    delta = prepare(loss,derivative,displacement)
    means = delta.mean(-1)
    base = loss.mean(-1)
    msd = displacement.mean(-1)
    by_setting,cells,summary = [],[],[]
    for i,j in np.ndindex(2,2):
        group = dict(width=WIDTHS[i],arch=ARCHS[j])
        block = means[:,:,i,j]
        per_setting = stats(block.reshape(1,24,2,2,4))[0]
        for (m,t,k),v in zip(KEYS,per_setting):
            by_setting.append(dict(**group,map=m,step=t,metric=k,
                                   estimate=v if np.isfinite(v) else None))
        for h,m in enumerate(MAPS):
            a,b = block[:,:,:,h,0].transpose(2,0,1)
            for p,t in enumerate(T,1):
                u,v = block[:,:,:,h,p].transpose(2,0,1)
                numeric = []
                for s,o in np.ndindex(6,4):
                    record = dict()
                    for r,who in enumerate(('cc','cs')):
                        key = (s,o,i,j,r,h)
                        gain = means[key][p]
                        linear = means[key][0]*t
                        record.update({who+'_base':base[key][0],who+'_loss':base[key][p],
                                       who+'_derivative':-means[key][0],who+'_gain':gain,
                                       who+'_linear':linear,who+'_abs_error':abs(gain-linear),
                                       who+'_msd':msd[key]})
                    record.update(opposite=int(opposite(u[s,o],v[s,o])),
                                  slope_opposite=int(opposite(a[s,o],b[s,o])),
                                  joint=u[s,o]+v[s,o],linear_joint=t*(a[s,o]+b[s,o]),
                                  abs_joint=abs(u[s,o]+v[s,o]),
                                  abs_linear_joint=abs(t*(a[s,o]+b[s,o])))
                    numeric.append(record)
                    cells.append(dict(**group,map=m,step=t,start=s,seed=50111+s,order=o,**record))
                summary.append(dict(**group,map=m,step=t,
                                    **{k:np.mean([r[k] for r in numeric]) for k in numeric[0]}))
    return dict(tests=tests(delta,n),cells=cells,summary=summary,settings=by_setting)


def self_test():
    docs = 7
    b = np.ones((6,4,2,2,2,2,docs))
    slope = b*.125
    slope[:,:,:,:,1,0] *= -1
    loss = np.full((*b.shape[:-1],4,docs),4.)
    loss[...,1:,:] -= slope[...,None,:]*T[:,None]
    out = tables(loss,-slope,b,101)
    assert {k:len(v) for k,v in out.items()}==dict(tests=33,cells=576,summary=24,settings=132)
    for r in out['tests']:
        y = (r['map']!='difference') if r['metric']=='fidelity' else (r['map']!='conjugate')
        assert r['estimate']==r['lo']==r['hi']==int(y)
    # Opposite directions with unequal magnitude, and different levels of fidelity.
    x = np.zeros((1,2,2,2,4))
    x[0,:,0,0,:] = [2,1,1,-2]
    x[0,:,1,0,:] = [-1,-1,-.5,1]
    z = dict(zip(KEYS,stats(x)[0]))
    assert abs(z['aligned','slope','cancellation']-2/3)<1e-12
    assert z['aligned','1','fidelity']==.5
    assert np.isnan(z['conjugate','1','fidelity']) and np.isnan(z['difference','1','cancellation'])
    assert not opposite(0.,-1.) and not opposite(EPS,-1.)
    all_zero = tests(np.zeros((*b.shape[:-1],4,docs)),23)
    assert all(r['undefined_draws']==23 and r['lo'] is None
               for r in all_zero if r['metric']!='opposition')
    # Reselect crossed fits only after the paired report mean.
    n = 43
    delta = np.random.default_rng(47).normal(size=(*b.shape[:-1],4,docs))
    g = np.random.default_rng(SEED)
    s,o,d = [g.integers(k,size=(n,k)) for k in (6,4,docs)]
    direct = []
    for ss,oo,dd in zip(s,o,d):
        subset = np.take(np.take(np.take(delta,ss,0),oo,1),dd,-1)
        direct.append(stats(subset.mean(-1).reshape(1,96,2,2,4))[0])
    for k in (1,11,43):
        np.testing.assert_allclose(draws(delta,n,k),direct,atol=1e-13,rtol=0)
    print('Reciprocal directions, fidelity, cancellation, undefined ratios and crossed draws passed.')


if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use no arguments or --self-test')
    else:
        from replay import verified
        loss,derivative,displacement = verified()
        assert loss.shape[-1]==1024
        with open('../xpiecealign-v1/cells.csv') as f:
            reproduce(loss,csv.DictReader(f))
        print('All 384 archived cells matched.')
        for name,rows in tables(loss,derivative,displacement).items():
            with open(name+'.csv','w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
