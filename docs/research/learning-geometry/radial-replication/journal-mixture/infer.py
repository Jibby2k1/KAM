"""Frozen count-mixture comparisons. See PLAN.md for scope and orientation."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

if not __debug__:
    raise RuntimeError('Assertions required')

ARCHS = ('dot', 'radial')
VARIANTS = ('count', 'SS-C', 'CC-C', 'mixSS', 'mixCC')
METRICS = ('cal', 'logrank', 'accuracy', 'mrr')
DRAWS = 50000
RNG_SEED = 51077
TAIL = .025 / 44


def validate(x):
    assert x.shape == (6,4,2,5,x.shape[-2],4) and x.shape[-2] > 0
    assert x.dtype == np.float64 and np.isfinite(x).all()
    cal, lr, acc, mrr = np.moveaxis(x,-1,0)
    assert np.all((lr >= 0) & (lr <= cal + 1e-10) & (lr <= np.log(2046)+1e-10))
    assert np.all((acc >= 0) & (acc <= mrr+1e-10) & (mrr <= 1))
    assert np.all(x[:,:,:,0] == x[0,0,0,0])
    for neural, mix in [(1,3), (2,4)]:
        assert np.all(cal[:,:,:,mix] <= (cal[:,:,:,0]+cal[:,:,:,neural])/2+1e-10)


def metadata():
    root = Path('intake')
    hashes = {f:h for h,f in (r.split('  ',1) for r in (root/'SEAL.sha256').read_text().splitlines())}
    def checked(f):
        p = root/f
        assert hashlib.sha256(p.read_bytes()).hexdigest()==hashes[f]
        return p
    group, j, m = [np.load(checked(f'fresh-{k}.npy'),allow_pickle=False)
                   for k in ('group','journal','month')]
    assert group.shape==j.shape==m.shape==(1024,)
    assert all(np.issubdtype(x.dtype,np.integer) for x in [group,j,m])
    np.testing.assert_array_equal(np.unique(m),np.arange(3))
    np.testing.assert_array_equal(group,3*j+m)
    names = json.loads(checked('summary.json').read_text())['journals']
    names = sorted(names)
    assert len(names)==6
    np.testing.assert_array_equal(np.bincount(j),[33,24,156,114,389,308])
    assert np.array_equal(np.unique(group),np.arange(18))
    return group,names


def gap_check(main,logp):
    """Check each target before aggregating, avoiding exp(logp) underflow."""
    validate(main)
    assert logp.shape==(*main.shape[:3],3,main.shape[-2],150)
    assert logp.dtype==np.float64 and np.isfinite(logp).all() and logp.max()<=1e-10
    np.testing.assert_equal(np.all(logp[:,:,:,0]==logp[0,0,0,0]),True)
    log2 = np.log(2.)
    for cell in np.ndindex(6,4,2):
        c,s,b = logp[cell]
        ms,mb = [np.logaddexp(p,c)-log2 for p in [s,b]]
        u,v = [np.abs(p-c)/2 for p in [s,b]]
        gs,gb = [z+np.log1p(np.exp(-2*z))-log2 for z in [u,v]]
        np.testing.assert_allclose(ms-mb-(s-b)/2,gs-gb,atol=1e-10,rtol=0)
        losses = main[cell][...,0]
        np.testing.assert_allclose(losses,-np.stack([c,s,b,ms,mb]).mean(-1),atol=1e-10,rtol=0)
        np.testing.assert_allclose(losses[4]-losses[3]-(losses[2]-losses[1])/2,
                                   (gs-gb).mean(-1),atol=1e-10,rtol=0)


def contrasts(main):
    validate(main)
    delta = {}
    for i, arch in enumerate(ARCHS):
        count, ss, cc, ms, mc = np.moveaxis(main[:,:,i], 2, 0)
        effects = dict(neural=cc-ss, mixed=mc-ms)
        effects.update({'count-ss': count-ms, 'count-cc': count-mc,
                        'neural-ss': ss-ms, 'neural-cc': cc-mc,
                        'interaction': (mc-ms)-(cc-ss)})
        for label, effect in effects.items():
            for col, metric in enumerate(METRICS[:3]):
                delta[arch+'-'+label,metric] = effect[...,col]*(-1 if col==2 else 1)
        delta[arch+'-beyond-half','cal'] = (mc[...,0]-ms[...,0])-(cc[...,0]-ss[...,0])/2
    return list(delta), np.stack(list(delta.values()))


def scores(x):
    return dict(zip(METRICS, x), ppl=np.exp(x[0]))


def resample(delta,group,n=DRAWS,chunk=500):
    assert delta.shape==(44,6,4,len(group))
    np.testing.assert_array_equal(np.unique(group),np.arange(18))
    rng = np.random.Generator(np.random.PCG64(RNG_SEED))
    s = rng.integers(6,size=(n,6),dtype=np.int64)
    o = rng.integers(4,size=(n,4),dtype=np.int64)
    m = rng.integers(3,size=(n,6,3),dtype=np.int64)
    counts = (m[...,None]==np.arange(3)).sum(axis=2)
    sizes = np.bincount(group).reshape(6,3)
    totals = (counts*sizes).sum(-1,keepdims=True)
    w = counts/totals*(sizes.sum(1,keepdims=True)/len(group))
    np.testing.assert_allclose((w*sizes).sum(-1),np.broadcast_to(
        sizes.sum(1)/len(group),(n,6)),rtol=0,atol=1e-14)
    sums = np.stack([delta[...,group==k].sum(-1) for k in range(18)])
    flat = sums.reshape(18,-1)
    draws = np.empty((n,44))
    for i in range(0,n,chunk):
        end = min(n,i+chunk)
        b = end-i
        x = (w[i:end].reshape(b,18)@flat).reshape(b,44,6,4).transpose(0,2,3,1)
        draws[i:end] = x[np.arange(b)[:,None,None],s[i:end,:,None],o[i:end,None,:]].mean((1,2))
    return draws


def breakdown(main,keys,delta,group,names):
    # Restricted to pooled strata. No work identifiers or individual scores.
    effects,summary,omit = [],[],[]
    per_doc = delta.mean((1,2))
    absolute = main.mean((0,1))
    def report(scope,j,mask,month=''):
        info = dict(scope=scope,journal=names[j],month=month,works=int(mask.sum()))
        for (name,metric),mean in zip(keys,per_doc[:,mask].mean(1)):
            target = omit if scope=='omit' else effects
            target.append(dict(**info,contrast=name,metric=metric,estimate=mean))
        for a,v in np.ndindex(2,5):
            summary.append(dict(**info,arch=ARCHS[a],variant=VARIANTS[v],
                                **scores(absolute[a,v,mask].mean(0))))
    for j in range(6):
        report('journal',j,group//3==j)
        report('omit',j,group//3!=j)
        for m in range(3):
            report('journal-month',j,group==3*j+m,f'2025-{m+1:02d}')
    return dict(strata=effects,strata_scores=summary,leave_journal=omit)


def identity(s, o):
    return dict(start=s, seed=50411+s, order=o)


def tables(main, group, names, n=DRAWS):
    keys, delta = contrasts(main)
    lo, hi = np.quantile(resample(delta, group, n), [TAIL, 1-TAIL], axis=0, method='linear')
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
    means, cells = [], []
    m = main.mean(-2)
    for j, k in np.ndindex(2, 5):
        key = dict(arch=ARCHS[j], variant=VARIANTS[k])
        values = m[:, :, j, k]
        means.append(dict(**key, **scores(values.mean((0, 1)))))
        for s, o in np.ndindex(6, 4):
            cells.append(dict(**key, **identity(s, o), **scores(values[s, o])))
    return dict(tests=tests, scores=means, cells=cells, contrasts=paired, margins=margins,
                **breakdown(main,keys,delta,group,names))


def self_test():
    group = np.repeat(np.arange(18),1+np.arange(18)%5)
    names = list('ABCDEF')
    rng = np.random.default_rng(2)
    lp = -rng.uniform(.01,8,size=(6,4,2,3,len(group),150))
    lp[:,:,:,0] = lp[0,0,0,0]
    x = np.empty((6,4,2,5,len(group),4))
    x[...] = [1.,0.,.1,.3]
    x[:,:,:,:3,:,0] = -lp.mean(-1)
    for j in (1,2):
        x[:,:,:,j+2,:,0] = -np.log((np.exp(lp[:,:,:,0])+np.exp(lp[:,:,:,j]))/2).mean(-1)
    gap_check(x,lp)
    keys,delta = contrasts(x)
    for a,arch in enumerate(ARCHS):
        gaps = np.log(np.cosh((lp[:,:,a,1:]-lp[:,:,a,:1])/2)).mean(-1)
        np.testing.assert_allclose(delta[keys.index((arch+'-beyond-half','cal'))],
                                   gaps[:,:,0]-gaps[:,:,1],atol=1e-13,rtol=0)
    delta = rng.normal(size=delta.shape)
    n = 67
    r = np.random.default_rng(51077)
    starts,orders,months = r.integers(6,size=(n,6)),r.integers(4,size=(n,4)),r.integers(3,size=(n,6,3))
    direct = []
    for ss,oo,mm in zip(starts,orders,months):
        doc = delta[:,ss[:,None],oo[None,:],:].mean((1,2))
        value = np.zeros(44)
        for j in range(6):
            sampled = np.concatenate([doc[:,group==3*j+t] for t in mm[j]],axis=1)
            value += sampled.mean(1)*np.mean(group//3==j)
        direct.append(value)
    for chunk in [1,13,n]:
        np.testing.assert_allclose(resample(delta,group,n,chunk),direct,atol=1e-13,rtol=0)
    out = tables(x,group,names,n)
    assert {k:len(v) for k,v in out.items()}==dict(
        tests=44,scores=10,cells=240,contrasts=1056,margins=440,
        strata=1056,strata_scores=300,leave_journal=264)
    for row in out['leave_journal']:
        k = keys.index((row['contrast'],row['metric']))
        keep = group//3!=names.index(row['journal'])
        assert row['works']==keep.sum()
        np.testing.assert_allclose(row['estimate'],contrasts(x[...,keep,:])[1][k].mean(),atol=1e-13)
    assert TAIL==.05/88
    print('Log-cosh, cluster weighting, paired draws, all deletion means and table shapes passed.')


if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use --self-test or no arguments')
    else:
        from replay import verified
        group,names = metadata()
        main,logp = verified()
        gap_check(main,logp)
        print('Verified log-cosh identity on all paired targets.')
        for name,rows in tables(main,group,names).items():
            with open(name+'.csv','w',newline='') as f:
                w = csv.DictWriter(f,fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)
