"""Independent score and decision audit using only replay-verified arrays.

Bootstrap original arm means before applying contrasts. No imports from
the analysis or decision implementations. Run with --self-test first.
"""
import ast
import csv
from pathlib import Path
import sys

import numpy as np

if not __debug__:
    raise RuntimeError('Assertions required')

ARCH = ('dot','radial')
VARIANT = ('count','SS-C','CC-C','mixSS','mixCC')
METRIC = ('cal','logrank','accuracy','mrr')
WEIGHTS = {
    'neural':      [0,-1, 1, 0, 0],
    'mixed':       [0, 0, 0,-1, 1],
    'interaction': [0, 1,-1,-1, 1],
    'count-ss':    [1, 0, 0,-1, 0],
    'count-cc':    [1, 0, 0, 0,-1],
    'neural-ss':   [0, 1, 0,-1, 0],
    'neural-cc':   [0, 0, 1, 0,-1],
}
KEYS = [(a+'-'+e,m) for a in ARCH for e in WEIGHTS for m in METRIC[:3]]


def effects(means):
    """... x architecture x component x metric -> ... x test."""
    w = np.array(list(WEIGHTS.values()))
    d = np.einsum('...avm,kv->...akm', means[...,:3], w)
    return (d*[1,1,-1]).reshape(*means.shape[:-3],42)


def draws(x,n=50000,chunk=200):
    g = np.random.Generator(np.random.PCG64(50777))
    s = g.integers(0,6,(n,6),dtype=np.int64)
    o = g.integers(0,4,(n,4),dtype=np.int64)
    size = x.shape[-2]
    data = np.moveaxis(x[...,:3], -2, 0).reshape(size,-1)
    result = []
    for i in range(0,n,chunk):
        k = min(chunk,n-i)
        idx = g.integers(0,size,(k,size),dtype=np.int64)
        counts = np.stack([np.bincount(row,minlength=size) for row in idx])
        arm = (counts.astype(float) @ data).reshape(k,6,4,2,5,3)
        chosen = arm[np.arange(k)[:,None,None],s[i:i+k,:,None],o[i:i+k,None,:]]
        result.append(effects(chosen.mean(axis=(1,2))/size))
    return np.concatenate(result)


def interval(sample):
    # Linear interpolation between order statistics, independent of np.quantile.
    sort = np.sort(sample,axis=0)
    def endpoint(q):
        i = (len(sort)-1)*q
        lo = int(i)
        return sort[lo]+(i-lo)*(sort[lo+1]-sort[lo])
    return np.stack([endpoint(.05/84),endpoint(1-.05/84)])


def decisions(paired,bounds,tol=0):
    signs = {}
    for arch in ARCH:
        for name in WEIGHTS:
            label = arch+'-'+name
            def sign(metrics):
                ix = [KEYS.index((label,m)) for m in metrics]
                cells = paired[:,:,ix]
                for direction,limit in [(1,bounds[0]),(-1,bounds[1])]:
                    if np.min(limit[ix]*direction)<=tol:
                        continue
                    if 'cal' in metrics and direction*cells[:,:,0].mean()<.001:
                        continue
                    starts = np.min(direction*cells.mean(axis=1),axis=1)
                    if (starts>tol).sum()>=5 and np.min(direction*cells.mean(axis=0))>tol:
                        return 'positive' if direction==1 else 'negative'
                return 'unresolved'
            signs[label] = sign(['cal','logrank']),sign(['accuracy'])
    summary = {}
    for arch in ARCH:
        ok = {e for e in WEIGHTS if signs[arch+'-'+e][0]=='positive'}
        summary[arch] = dict(survival={'neural','mixed'}<=ok,
                             mixSS_beats_both={'neural-ss','count-ss'}<=ok,
                             mixCC_beats_both={'neural-cc','count-cc'}<=ok)
    joint = {k:summary['dot'][k] and summary['radial'][k] for k in summary['dot']}
    joint['both_blends_beat_inputs'] = joint['mixSS_beats_both'] and joint['mixCC_beats_both']
    summary['both'] = joint
    return signs,summary


def indexed(filename,fields,n):
    with open(filename+'.csv',newline='') as f:
        rows = list(csv.DictReader(f))
    result = {tuple(row[key] for key in fields.split()):row for row in rows}
    assert len(result)==n==len(rows),filename
    return result


def compare(a,b):
    np.testing.assert_allclose(np.asarray(a,dtype=float),b,rtol=0,atol=1e-11)


def audit(x,log):
    assert x.shape==(6,4,2,5,1024,4) and np.isfinite(x).all()
    scores = indexed('scores','arch variant',10)
    cells = indexed('cells','arch variant seed order',240)
    tests = indexed('tests','contrast metric',42)
    pairs = indexed('contrasts','contrast metric seed order',1008)
    margins = indexed('margins','contrast metric axis index',420)
    means = x.mean(axis=-2)
    for a,v in np.ndindex(2,5):
        key = ARCH[a],VARIANT[v]
        def check(r,values):
            compare([r[m] for m in METRIC],values)
            compare(r['ppl'],np.exp(values[0]))
        check(scores[key],x[:,:,a,v].mean(axis=(0,1,2)))
        for i,j in np.ndindex(6,4):
            r = cells[key+(str(50411+i),str(j))]
            assert int(r['start'])==i
            check(r,means[i,j,a,v])
    paired = effects(means)
    compare([tests[k]['estimate'] for k in KEYS],paired.mean((0,1)))
    for i,j in np.ndindex(6,4):
        rows = [pairs[k+(str(50411+i),str(j))] for k in KEYS]
        assert all(int(r['start'])==i for r in rows)
        compare([r['estimate'] for r in rows],paired[i,j])
    for label,axis in [('start',1),('order',0)]:
        for i,row in enumerate(paired.mean(axis)):
            compare([margins[k+(label,str(i))]['estimate'] for k in KEYS],row)
    bounds = interval(draws(x))
    published = np.array([[tests[k][b] for k in KEYS] for b in ('lo','hi')],dtype=float)
    compare(published,bounds)
    signs,summary = decisions(paired,bounds)
    # Check that treating sub-picounit departures from zero as ties cannot
    # change any decision in this alternative floating-point contraction.
    assert (signs,summary)==decisions(paired,bounds,tol=1e-12)
    lines = log.splitlines()
    for label,(primary,accuracy) in signs.items():
        assert f'{label} NLL and log rank {primary} top one {accuracy}' in lines,label
    for label,claims in summary.items():
        matches = [r for r in lines if r.startswith(label+' {')]
        assert len(matches)==1 and ast.literal_eval(matches[0].split(' ',1)[1])==claims
    print('Checked 10 scores, 240 model cells, 1008 paired cells, 420 margins and 42 contrasts.')
    print('Independent component-first bootstrap verified 84 endpoints. Maximum absolute difference',
          float(np.max(np.abs(published-bounds))))
    print('Verified 14 joint and 14 accuracy decisions and all shared conclusions.')


def self_test():
    rng = np.random.default_rng(19)
    fixture = np.zeros((2,5,4))
    fixture[...] = np.array([1.,3.,8.,2.,4.])[:,None]*[1,.5,.01,0]
    fixture[1] *= 2
    result = effects(fixture)
    expected = {'neural':5,'mixed':2,'interaction':-3,'count-ss':-1,'count-cc':-3,
                'neural-ss':1,'neural-cc':4}
    for i,(label,m) in enumerate(KEYS):
        a,e = label.split('-',1)
        target = expected[e]*(ARCH.index(a)+1)*[1,.5,-.01][METRIC.index(m)]
        compare(result[i],target)
    x = rng.normal(size=(6,4,2,5,13,4))
    x[:,:,:,0] = x[0,0,0,0]
    n = 91
    g = np.random.default_rng(50777)
    s,o,d = [g.integers(k,size=(n,k)) for k in (6,4,13)]
    direct = []
    for a,b,c in zip(s,o,d):
        sub = np.take(np.take(np.take(x,a,axis=0),b,axis=1),c,axis=4)
        direct.append(effects(sub.mean((0,1,4))))
    for k in [1,12,n]:
        compare(draws(x,n,k),direct)
    compare(interval(direct),np.quantile(direct,[.025/42,1-.025/42],axis=0))
    signs,summ = decisions(np.broadcast_to(result,(6,4,42)),np.stack([result,result]))
    assert signs['radial-interaction']==('negative','positive')
    assert summ['both']['survival'] and not summ['both']['both_blends_beat_inputs']
    print('Synthetic 42 directions, direct Cartesian sampling, interpolation and decisions passed.')


if __name__=='__main__':
    self_test()
    if not sys.argv[1:]:
        log = Path('decision.log').read_text()
        assert 'both {' in log
        from replay import load
        audit(load(),log)
    elif sys.argv[1:]!=['--self-test']:
        raise SystemExit('Use --self-test or no arguments.')
