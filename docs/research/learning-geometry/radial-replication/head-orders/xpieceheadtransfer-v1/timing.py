"""Frozen development head selection at each checkpoint. See STATS.md."""
import csv
import sys
import numpy as np

if not __debug__:
    raise RuntimeError('Assertions required.')

STEPS = (0,32,128,512,1024,1536,2048)
ARCHS = ('dot','radial')
METRICS = ('cal','logrank')
DRAWS = 50000
RNG_SEED = 51477
TAIL = .025/112


def ranks(costs,mass):
    assert mass.shape==(6,4,2,7,2,3)
    assert costs.shape==(*mass.shape,costs.shape[-2],2) and costs.shape[-2]>0
    assert np.isfinite(costs).all() and np.isfinite(mass).all()
    assert (mass>=0).all() and (mass<=1+1e-6).all()
    # Invert the stable sort to obtain the rank of each physical head.
    return np.argsort(np.argsort(mass,axis=-1,kind='stable'),axis=-1)


def groups(values,rank):
    """Select one head and average the other two in each paired fit."""
    mask = (rank==0).reshape(6,4,3,*([1]*(values.ndim-3)))
    return (values*mask).sum(2),(values*~mask).sum(2)/2


def contrasts(costs,mass):
    rank = ranks(costs,mass)
    delta = {}
    for a,arch in enumerate(ARCHS):
        for l in (0,1):
            key = f'{arch}-{l+1}'
            for i,t in enumerate(STEPS):
                for mode,u in [('now',i),('final',6)]:
                    if i==6 and mode=='now':
                        continue
                    picked,other = groups(costs[:,:,a,u,l],rank[:,:,a,i,l])
                    for j,m in enumerate(METRICS):
                        delta[f'{key}-{mode}-{t}',m] = picked[...,j]-other[...,j]
            for m in METRICS:
                change = delta[key+'-final-32',m]-delta[key+'-final-0',m]
                same = np.all((rank[:,:,a,0,l]==0)==(rank[:,:,a,1,l]==0),axis=-1)
                assert np.all(change[same]==0)
                delta[key+'-final-32-minus-0',m] = change
    assert len(delta)==112
    return list(delta),np.stack(list(delta.values()))


def descriptive(costs,mass):
    rank = ranks(costs,mass)
    means = costs.mean(axis=-2)
    heads,selection = [],[]
    for a,i,l in np.ndindex(2,7,2):
        key = dict(arch=ARCHS[a],layer=l+1,step=STEPS[i])
        r = rank[:,:,a,i,l]
        h = r.argmin(axis=2)
        end = rank[:,:,a,-1,l].argmin(axis=2)
        for s,o,j in np.ndindex(6,4,3):
            loc = s,o,a,i,l,j
            heads.append(dict(**key,**identity(s,o),head=j,rank=r[s,o,j],
                              selected=int(j==h[s,o]),selected_final=int(j==end[s,o]),
                              mass=mass[loc],cal=means[loc][0],logrank=means[loc][1]))
        row = dict(**key,same_final=int((h==end).sum()),same_final_rate=(h==end).mean(),
                   **{f'head_{j}_rate':(h==j).mean() for j in range(3)})
        for g,values in zip(('selected','other'),groups(mass[:,:,a,i,l],r)):
            row[g+'_mass'] = values.mean()
        for mode,u in [('now',i),('final',6)]:
            for g,values in zip(('selected','other'),groups(means[:,:,a,u,l],r)):
                for j,m in enumerate(METRICS):
                    row[f'{g}_{mode}_{m}'] = values[...,j].mean()
        selection.append(row)
    return dict(heads=heads,selection=selection)


def resample(delta, n=DRAWS, chunk=512):
    """Return draw x test, avoiding a draw x test x cell x report array."""
    reports = delta.shape[-1]
    assert delta.shape == (112, 6, 4, reports)
    rng = np.random.Generator(np.random.PCG64(RNG_SEED))

    def weights(num, k):
        ix = rng.integers(k, size=(num, k), dtype=np.int64)
        ix += np.arange(num)[:, None] * k
        return np.bincount(ix.ravel(), minlength=num*k).reshape(num, k)

    s = weights(n, 6)
    o = weights(n, 4)
    cell = (s[:, :, None]*o[:, None, :]).reshape(n, 24)
    flat = np.ascontiguousarray(delta.reshape(112*24, reports))
    draws = np.empty((n, 112))
    for j in range(0, n, chunk):
        k = min(n-j, chunk)
        counts = weights(k, reports).astype(np.float64)
        v = (counts @ flat.T).reshape(k, 112, 24)
        draws[j:j+k] = np.einsum('btc,bc->bt', v, cell[j:j+k])/(24*reports)
    return draws


def identity(s, o):
    return dict(start=s, seed=50111+s, order=o)


def tables(costs, mass, n=DRAWS):
    keys, delta = contrasts(costs,mass)
    lo, hi = np.quantile(resample(delta, n), [TAIL, 1-TAIL], axis=0, method='linear')
    tests, paired, margins = [], [], []
    for j, (label, metric) in enumerate(keys):
        key = dict(contrast=label, metric=metric)
        x = delta[j].mean(-1)
        counts = {}
        for name, vals in [('start', x.mean(1)), ('order', x.mean(0)), ('cell', x.ravel())]:
            counts['positive_'+name+'s'] = int((vals > 0).sum())
            counts['negative_'+name+'s'] = int((vals < 0).sum())
            if name != 'cell':
                for i, val in enumerate(vals):
                    margins.append(dict(**key, axis=name, index=i, estimate=val))
        tests.append(dict(**key, estimate=x.mean(), lo=lo[j], hi=hi[j], **counts))
        for s, o in np.ndindex(6, 4):
            paired.append(dict(**key, **identity(s, o), estimate=x[s, o]))
    return dict(tests=tests,contrasts=paired,margins=margins,**descriptive(costs,mass))


def self_test():
    rng = np.random.default_rng(7)
    mass = rng.random((6,4,2,7,2,3))
    mass[:,:,0,0,1] = [.2,.2,.4]
    mass[:,:,0,1,1] = [.6,.4,.1]
    mass[0,0,0,1,1] = [.1,.5,.1]
    mass[:,:,0,-1,1] = [.6,.4,.1]
    costs = rng.normal(size=(*mass.shape,7,2))
    costs[:,:,0,-1,1] = np.array([0.,2.,6.])[:,None,None]*[1,-1]
    keys,d = contrasts(costs,mass)
    ix = keys.index(('dot-2-final-32-minus-0','cal'))
    assert (d[ix,0,0]==0).all() and (d[ix,1:]==9).all()
    assert (d[keys.index(('dot-2-final-0','cal'))]==-4).all()
    # Independent lookup with argmin and the analytic 3/2 contrast identity.
    for a,arch in enumerate(ARCHS):
        for l in (0,1):
            pick = np.argmin(mass[:,:,a,:,l],axis=-1)
            for mode in ('now','final'):
                for i,t in enumerate(STEPS):
                    u = i if mode=='now' else 6
                    if mode=='now' and i==6:
                        continue
                    v = costs[:,:,a,u,l]
                    chosen = v[np.arange(6)[:,None],np.arange(4)[None,:],pick[:,:,i]]
                    expected = 1.5*(chosen-v.mean(2))
                    for j,m in enumerate(METRICS):
                        actual = d[keys.index((f'{arch}-{l+1}-{mode}-{t}',m))]
                        np.testing.assert_allclose(actual,expected[...,j],atol=1e-13,rtol=0)
    t = tables(costs,mass,97)
    assert {k:len(v) for k,v in t.items()}==dict(
        tests=112,contrasts=2688,margins=1120,heads=2016,selection=28)
    means = {(r['contrast'],r['metric']):r['estimate'] for r in t['tests']}
    for r in t['selection']:
        if r['step']==2048:
            assert r['same_final_rate']==1
        if r['arch']=='dot' and r['layer']==2 and r['step']==32:
            assert r['same_final']==23
        for m in METRICS:
            label = f"{r['arch']}-{r['layer']}-final-{r['step']}"
            np.testing.assert_allclose(r['selected_final_'+m]-r['other_final_'+m],
                                       means[label,m],atol=1e-13,rtol=0)
    n = 101
    g = np.random.default_rng(51477)
    s,o,p = [g.integers(k,size=(n,k)) for k in [6,4,7]]
    direct = np.stack([d[:,x[:,None,None],y[None,:,None],z].mean((1,2,3))
                       for x,y,z in zip(s,o,p)])
    for chunk in (1,13,n):
        np.testing.assert_allclose(resample(d,n,chunk),direct,atol=1e-13,rtol=0)
    print('Stable ties, physical head identity, factorial gaps, agreement, tables and crossed draws passed.')


if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use --self-test or no arguments.')
    else:
        from replay import verified
        costs,mass = verified()
        assert costs.shape[-2]==1024
        for name,rows in tables(costs,mass).items():
            with open(name+'.csv','w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
