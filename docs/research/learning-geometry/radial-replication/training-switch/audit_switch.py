"""Read-only audit of the opened RFC 2x2 switch study. Reuse only replay.verified()."""
import ast
import csv
import os
from pathlib import Path
import sys
import numpy as np

if not __debug__:raise RuntimeError('Enable assertions')
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
ARCH=('dot','radial')
DEP=('neural','mix')
ARMS=('count','OO','DO','OD','DD','mixOO','mixDO','mixOD','mixDD')
METRICS=('cal','logrank','accuracy','mrr')
WEIGHTS={'DO-OO':[-1,1,0,0],'DD-OD':[0,0,-1,1],'OD-OO':[-1,0,1,0],
         'DD-DO':[0,-1,0,1],'interaction':[1,-1,-1,1]}
KEYS=[(f'{a}-{d}-{effect}',m) for a in ARCH for d in DEP for effect in WEIGHTS for m in METRICS[:3]]


def check(a,b):
    np.testing.assert_allclose(np.asarray(a,dtype=float),b,atol=1e-11,rtol=0)


def contrasts(values):
    y=values[...,1:,:3].reshape(*values.shape[:-3],2,2,4,3)
    z=np.einsum('...advm,kv->...adkm',y,np.array(list(WEIGHTS.values())))
    return (z*[1,1,-1]).reshape(*values.shape[:-3],60)


def sample(x,n=50000,chunk=256):
    rng=np.random.Generator(np.random.PCG64(51177))
    s=rng.integers(6,size=(n,6),dtype=np.int64)
    o=rng.integers(4,size=(n,4),dtype=np.int64)
    d=x.shape[-2]
    mat=np.ascontiguousarray(np.moveaxis(x[...,:3],-2,0).reshape(d,-1))
    result=np.empty((n,60))
    for start in range(0,n,chunk):
        size=min(n-start,chunk)
        indices=rng.integers(d,size=(size,d),dtype=np.int64)
        mult=np.array([np.bincount(row,minlength=d) for row in indices],dtype=float)
        arm=(mult@mat).reshape(size,6,4,2,9,3)/d
        selection=arm[np.arange(size)[:,None,None],s[start:start+size,:,None],o[start:start+size,None,:]]
        result[start:start+size]=contrasts(selection.mean((1,2)))
    return result


def bounds(y):
    # Independent interpolation of two tails. Symmetry of probabilities
    # lets the same fraction apply to both sorted directions.
    y=np.sort(y,axis=0)
    p=(len(y)-1)/2400
    j=int(p)
    return np.stack([(1-(p-j))*z[j]+(p-j)*z[j+1] for z in (y,y[::-1])])


def conclusions(cells,ci,tol=0.):
    assert cells.shape==(6,4,60) and ci.shape==(2,60)
    results={}
    claims={}
    for d in DEP:
        for a in ARCH:
            key=a+'-'+d
            for effect in WEIGHTS:
                label=key+'-'+effect
                def verdict(metrics):
                    ids=[KEYS.index((label,m)) for m in metrics]
                    for sign,limit,word in ((1,ci[0],'positive'),(-1,ci[1],'negative')):
                        if (sign*limit[ids]<=tol).any():continue
                        values=sign*cells[:,:,ids]
                        if 'cal' in metrics and values[:,:,0].mean()<.001:continue
                        if (values.mean(0)>tol).all() and (values.mean(1)>tol).all(1).sum()>=5:
                            return word
                    return 'unresolved'
                results[label]=(verdict(METRICS[:2]),verdict(['accuracy']))
            pos={k for k in WEIGHTS if results[key+'-'+k][0]=='positive'}
            claims[key]=dict(early_harm={'DO-OO','DD-OD'}<=pos,
                             late_harm={'OD-OO','DD-DO'}<=pos,
                             superadditive='interaction' in pos,
                             subadditive=results[key+'-interaction'][0]=='negative')
        claims['both-'+d]={k:all(claims[a+'-'+d][k] for a in ARCH) for k in claims['dot-'+d]}
    return results,claims


def self_test():
    x=np.full((2,9,4),0.)
    x[:]=np.array([5,2,3,5,8,3,5,6,7])[:,None]*[1,.5,-.01,0]
    x[1]*=2
    got=contrasts(x)
    expected={'neural':[1,3,3,5,2],'mix':[2,1,3,2,-1]}
    for i,(label,m) in enumerate(KEYS):
        a,d,e=label.split('-',2)
        check(got[i],expected[d][list(WEIGHTS).index(e)]*(1+ARCH.index(a))*[1,.5,.01][METRICS.index(m)])
    random=np.random.default_rng(935).normal(size=(6,4,2,9,31,4))
    n=39
    g=np.random.default_rng(51177)
    s,o,d=[g.integers(k,size=(n,k)) for k in (6,4,31)]
    literal=np.stack([contrasts(random.take(i,0).take(j,1).take(k,4).mean((0,1,4))) for i,j,k in zip(s,o,d)])
    for chunk in (1,8,n):
        check(sample(random,n,chunk),literal)
    check(bounds(literal),np.quantile(literal,[.025/60,1-.025/60],axis=0))
    cells=np.broadcast_to(got,(6,4,60)).copy()
    ci=np.stack([got,got])
    flags,claims=conclusions(cells,ci)
    assert claims['both-neural']['superadditive'] and claims['both-mix']['subadditive']
    assert flags['dot-mix-interaction']==('negative','negative')
    cells[0,:,0]=0
    cells[1,:,1]=0
    assert not conclusions(cells,ci)[1]['both-neural']['early_harm']
    ci[0,KEYS.index(('dot-mix-DO-OO','cal'))]=0
    assert conclusions(cells,ci)[0]['dot-mix-DO-OO']==('unresolved','positive')
    print('Synthetic tests passed for all 60 directions, paired Cartesian sampling, interpolation, common starts, zero bounds and interactions.')


def read(name,fields,n):
    with (ROOT/(name+'.csv')).open() as file:
        rows=list(csv.DictReader(file))
    keyed={tuple(r[k] for k in fields.split()):r for r in rows}
    assert len(rows)==len(keyed)==n
    return keyed


def audit():
    log=(ROOT/'decision.log').read_text().splitlines()
    assert len(log)==26 and any(line.startswith('both-neural {') for line in log)
    prev=Path.cwd()
    try:
        os.chdir(ROOT)
        sys.path.insert(0,str(ROOT))
        import replay
        assert Path(replay.__file__).resolve()==ROOT/'replay.py'
        x,_=replay.verified()
    finally:
        os.chdir(prev)
    assert x.shape==(6,4,2,9,1024,4) and np.isfinite(x).all()
    for v in range(1,5):
        assert np.all(x[:,:,:,4+v,:,0]<=(x[:,:,:,0,:,0]+x[:,:,:,v,:,0])/2+1e-10)
    score=read('scores','arch variant',18)
    cells=read('cells','arch variant seed order',432)
    means=x.mean(-2)
    def verify(r,m):
        check([r[k] for k in METRICS],m)
        check(np.log(float(r['ppl'])),m[0])
    for a,v in np.ndindex(2,9):
        key=ARCH[a],ARMS[v]
        verify(score[key],x[:,:,a,v].mean((0,1,2)))
        for s,o in np.ndindex(6,4):
            row=cells[key+(str(s+50411),str(o))]
            assert int(row['start'])==s
            verify(row,means[s,o,a,v])
    tests=read('tests','contrast metric',60)
    margins=read('margins','contrast metric axis index',600)
    pairs=read('contrasts','contrast metric seed order',1440)
    paired=contrasts(np.moveaxis(x,-2,2)).mean(2)
    check(paired,contrasts(means))
    check([tests[k]['estimate'] for k in KEYS],paired.mean((0,1)))
    for s,o in np.ndindex(6,4):
        row=[pairs[k+(str(50411+s),str(o))] for k in KEYS]
        assert all(int(r['start'])==s for r in row)
        check([r['estimate'] for r in row],paired[s,o])
    for label,values in [('cell',paired.reshape(24,60)),('start',paired.mean(1)),('order',paired.mean(0))]:
        if label!='cell':
            for i,v in enumerate(values):
                check([margins[k+(label,str(i))]['estimate'] for k in KEYS],v)
        for sign,orient in ((1,'positive'),(-1,'negative')):
            check([tests[k][orient+'_'+label+'s'] for k in KEYS],(values*sign>0).sum(0))
    print('Checked 18 scores, 432 cells, 60 paired estimates, 1,440 contrasts, 600 margins and all signs.')
    ci=bounds(sample(x))
    archived=np.array([[float(tests[k][col]) for k in KEYS] for col in ('lo','hi')])
    check(ci,archived)
    print('50,000 component-first draws, 120 adjusted endpoints. Maximum error',abs(ci-archived).max())
    signs,claims=conclusions(paired,ci)
    assert (signs,claims)==conclusions(paired,ci,1e-12)
    for label,(main,acc) in signs.items():
        assert f'{label} NLL and log rank {main} top-one cost {acc}' in log
    for label,summary in claims.items():
        assert [ast.literal_eval(s.split(' ',1)[1]) for s in log if s.startswith(label+' {')]==[summary]
    print('Verified 20 joint decisions, 20 accuracy decisions and six claim bundles.')
    for j,(label,m) in enumerate(KEYS):
        if m=='cal':
            print(label,'NLL %.6f [%.6f, %.6f] logrank %.6f [%.6f, %.6f]'%(paired[:,:,j].mean(),*ci[:,j],paired[:,:,j+1].mean(),*ci[:,j+1]),*signs[label])
    print('Both neural',claims['both-neural'])
    print('Both blend',claims['both-mix'])


if __name__=='__main__':
    self_test()
    if not sys.argv[1:]:
        audit()
    elif sys.argv[1:]!=['--self-test']:
        raise SystemExit('Use --self-test or no arguments.')
