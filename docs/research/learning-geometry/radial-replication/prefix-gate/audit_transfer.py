"""Independent score and decision audit using only replay-verified arrays.

Bootstrap original arm means before applying contrasts. No imports from
the analysis or decision implementations. Run with --self-test first.
"""
import ast
import hashlib
import io
import csv
from pathlib import Path
import sys

import numpy as np

if not __debug__:
    raise RuntimeError('Assertions required')

ARCH = ('dot','radial')
VARIANT = ('count','ordinary','direct','rolled','mixOrdinary','mixDirect','mixRolled')
METRIC = ('cal','logrank','accuracy','mrr')
WEIGHTS = {
    'neural-ordinary-direct': [0,1,-1, 0,0, 0, 0],
    'neural-rolled-direct':   [0,0,-1, 1,0, 0, 0],
    'neural-ordinary-rolled': [0,1, 0,-1,0, 0, 0],
    'mix-ordinary-direct':    [0,0, 0, 0,1,-1, 0],
    'mix-rolled-direct':      [0,0, 0, 0,0,-1, 1],
    'mix-ordinary-rolled':    [0,0, 0, 0,1, 0,-1],
}
KEYS = [(a+'-'+e,m) for a in ARCH for e in WEIGHTS for m in METRIC[:3]]


def effects(means):
    """... x architecture x component x metric -> ... x test."""
    w = np.array(list(WEIGHTS.values()))
    d = np.einsum('...avm,kv->...akm', means[...,:3], w)
    return (d*[1,1,-1]).reshape(*means.shape[:-3],36)


def grouping():
    raw = (Path(__file__).resolve().parents[1]/'xpieceheadtransfer-v1/intake/fresh-group.npy').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='b467a6cefa6ae752823f261acbf7e99d97a9ee0393dcef7e4746273c366338fe'
    groups = np.load(io.BytesIO(raw),allow_pickle=False)
    assert groups.shape==(1024,) and set(groups)==set(range(166))
    return groups


def draws(x,n=50000,chunk=200):
    g = np.random.Generator(np.random.PCG64(52177))
    s = g.integers(0,6,(n,6),dtype=np.int64)
    o = g.integers(0,4,(n,4),dtype=np.int64)
    size = x.shape[-2]
    data = np.moveaxis(x[...,:3], -2, 0).reshape(size,-1)
    groups = grouping()
    assert size==len(groups)
    result = []
    for i in range(0,n,chunk):
        k = min(chunk,n-i)
        idx = g.integers(0,166,(k,166),dtype=np.int64)
        counts = np.stack([np.bincount(row,minlength=166)[groups] for row in idx])
        arm = (counts.astype(float) @ data).reshape(k,6,4,2,7,3)
        chosen = arm[np.arange(k)[:,None,None],s[i:i+k,:,None],o[i:i+k,None,:]]
        result.append(effects(chosen.mean(axis=(1,2))/counts.sum(1)[:,None,None,None]))
    return np.concatenate(result)


def interval(sample):
    # Linear interpolation between order statistics, independent of np.quantile.
    sort = np.sort(sample,axis=0)
    def endpoint(q):
        i = (len(sort)-1)*q
        lo = int(i)
        return sort[lo]+(i-lo)*(sort[lo+1]-sort[lo])
    return np.stack([endpoint(.05/72),endpoint(1-.05/72)])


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
        summary[arch] = {mode:{mode+'-ordinary-direct',mode+'-rolled-direct'}<=ok
                         for mode in ('mix','neural')}
    summary['both'] = {k:summary['dot'][k] and summary['radial'][k] for k in summary['dot']}
    return signs,summary


def indexed(filename,fields,n):
    with open(filename+'.csv',newline='') as f:
        rows = list(csv.DictReader(f))
    result = {tuple(row[key] for key in fields.split()):row for row in rows}
    assert len(result)==n==len(rows),filename
    return result


def compare(a,b):
    np.testing.assert_allclose(np.asarray(a,dtype=float),b,rtol=0,atol=1e-11)


def audit(x,w,log):
    assert w.shape==(6,4,2,2,9,2) and np.isfinite(w).all()
    weights = indexed('weights','arch variant step',36)
    detail = indexed('weight_cells','arch variant step seed order',864)
    for a,b,t in np.ndindex(2,2,9):
        step = str((0,32,128,512,1024,1536,2048,3072,4096)[t])
        key = ARCH[a],('direct','rolled')[b],step
        row = weights[key]
        z = w[:,:,a,b,t]
        compare([row['mean'],row['mean_within_fit_sd']],z.reshape(-1,2).mean(0))
        for s,o in np.ndindex(6,4):
            row = detail[key+(str(50411+s),str(o))]
            assert int(row['start'])==s
            compare([row['mean'],row['sd']],z[s,o])
    print('Verified 864 weight trajectory cells and 36 summaries.')
    assert x.shape==(6,4,2,7,1024,4) and np.isfinite(x).all()
    scores = indexed('scores','arch variant',14)
    cells = indexed('cells','arch variant seed order',336)
    tests = indexed('tests','contrast metric',36)
    pairs = indexed('contrasts','contrast metric seed order',864)
    margins = indexed('margins','contrast metric axis index',360)
    means = x.mean(axis=-2)
    for a,v in np.ndindex(2,7):
        key = ARCH[a],VARIANT[v]
        def check(r,values):
            compare([r[m] for m in METRIC],values)
            # Compare on the loss scale. Exponentiation amplifies absolute
            # summation error by a factor approximately equal to perplexity.
            compare(np.log(float(r['ppl'])),values[0])
            compare(r['ppl'],np.exp(float(r['cal'])))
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
    assert 'CORDIS blend gate passed '+str(summary['both']['mix']) in lines
    assert 'Neural-only gate passed '+str(summary['both']['neural']) in lines
    print('Checked 14 scores, 336 model cells, 864 paired cells, 360 margins and 36 contrasts.')
    print('Independent component-first bootstrap verified 72 endpoints. Maximum absolute difference',
          float(np.max(np.abs(published-bounds))))
    print('Verified 12 joint and 12 accuracy decisions and all shared conclusions.')


def self_test():
    rng = np.random.default_rng(19)
    fixture = np.zeros((2,7,4))
    fixture[...] = np.array([9.,8.,3.,1.,7.,2.,4.])[:,None]*[1, .5, -.01, 0]
    fixture[1] *= 2
    result = effects(fixture)
    expected = {'neural-ordinary-direct':5,'neural-rolled-direct':-2,
                'neural-ordinary-rolled':7,'mix-ordinary-direct':5,
                'mix-rolled-direct':2,'mix-ordinary-rolled':3}
    for i,(label,m) in enumerate(KEYS):
        a,e = label.split('-',1)
        target = expected[e]*(ARCH.index(a)+1)*[1,.5,.01][METRIC.index(m)]
        compare(result[i],target)
    x = rng.normal(size=(6,4,2,7,1024,4))
    x[:,:,:,0] = x[0,0,0,0]
    n = 15
    g = np.random.default_rng(52177)
    s,o,d = [g.integers(k,size=(n,k)) for k in (6,4,166)]
    direct = []
    grouping_ids = grouping()
    for a,b,call in zip(s,o,d):
        c = np.concatenate([np.flatnonzero(grouping_ids==j) for j in call])
        sub = np.take(np.take(np.take(x,a,axis=0),b,axis=1),c,axis=4)
        direct.append(effects(sub.mean((0,1,4))))
    for k in [1,12,n]:
        compare(draws(x,n,k),direct)
    compare(interval(direct),np.quantile(direct,[.025/36,1-.025/36],axis=0))
    pairs = np.broadcast_to(result,(6,4,36)).copy()
    signs,summ = decisions(pairs,np.stack([result,result]))
    assert signs['radial-neural-rolled-direct']==('negative','negative')
    assert summ['both']=={'mix':True,'neural':False}
    for j,m in enumerate(['cal','logrank']):
        idx = KEYS.index(('dot-mix-ordinary-direct',m))
        pairs[j,:,idx] = 0.
    assert not decisions(pairs,np.stack([result,result]))[1]['both']['mix']
    print('Synthetic directions, direct Cartesian sampling, interpolation, paired starts and decisions passed.')


if __name__=='__main__':
    self_test()
    if not sys.argv[1:]:
        log = Path('decision.log').read_text()
        assert 'Neural-only gate passed ' in log
        from replay import verified
        audit(*verified(),log)
    elif sys.argv[1:]!=['--self-test']:
        raise SystemExit('Use --self-test or no arguments.')
