"""Independent CPU audit for the article posterior experiment."""
from itertools import product
from pathlib import Path
from hashlib import sha256
import csv
import math
import numpy as np

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'xpieceprequential-v1'
MODELS=('dot','radial')
SEEDS=range(46101,46110)
SOURCES={'wire':32,'reviews':32,'xsum':48,'arxiv':48,'c4':48}
PERIODS=('early','middle','late','all')
# Loss of the left column minus loss of the right column.
PAIRS={'Dispersion':(0,1),'Matching':(1,2),'MeanBenefit':(3,1),'Position':(4,5),
       'OwnBenefit':(3,2),'OwnSwitch':(2,6),'HalfSwitch':(3,6),'RefitSwitch':(9,6),
       'DevSwitch':(8,6),'RollSwitch':(7,6)}
TAIL=.025/800


def read(path):
    digest,name=Path(str(path)+'.sha256').read_text().split()
    assert digest==sha256(path.read_bytes()).hexdigest() and Path(name).name==path.name
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def verify():
    raw=ROOT/'receipts'
    assert (raw/'RUN.sha256').read_bytes()==(ROOT/'RUN.sha256').read_bytes()
    for row in (ROOT/'RUN.sha256').read_text().splitlines():
        digest,name=row.split()
        if name.startswith(('newsfit','medfit')):
            base=ROOT.parent/('xpiecelearn-v1' if '-span' in name else 'xradial-scale-v1')
        elif name.startswith(('xsum','arxiv','c4')) and name.endswith('.npy'):
            base=ROOT.parent/'xpieceoutside-v1'
        else:
            base=ROOT
        assert sha256((base/name).read_bytes()).hexdigest()==digest,name
    names={f'{m}-{s}-{a}.npz' for m,s,a in product(MODELS,SEEDS,'LF')}
    assert {f.name for f in raw.glob('*.npz')}==names
    keys={'trace','rows','init','head','coef'}|{f'{k}{i}' for i in range(5) for k in ('panel','pre','bins','cross','path')}
    extra={'devphase'}|{f'diag{i}' for i in range(5)}
    data={}
    for m,s,a in product(MODELS,SEEDS,'LF'):
        name=f'{m}-{s}-{a}.npz'
        old=read(OLD/'receipts'/name)
        now=read(raw/name)
        assert set(old)==keys and set(now)==keys|extra
        for k,v in old.items():
            assert v.dtype==now[k].dtype
            np.testing.assert_array_equal(v,now[k],err_msg=name+' '+k)
        assert now['rows'].shape==(2048,7) and now['trace'].shape==(7,) and now['coef'].shape==(15,)
        dev=now['devphase']
        assert dev.shape==(3,) and np.isin(dev,np.linspace(0,1,11)).all()
        data[m,s,a]=now
    print('Verified all 36 training and coefficient replays, including 1,080 archived arrays.')
    return data


def validate(x,pre,path,dev):
    n=len(pre)
    assert x.shape==(n,3,16) and pre.shape==(n,6) and path.shape==(n,150,5)
    assert x.dtype==np.float64 and np.isfinite(x).all()
    assert np.all(x[:,:,:10]>=0) and np.all(x[:,:,10:]>=-1e-11) and np.all(x[:,:,10:]<=1+1e-11)
    assert np.all(x[:,:,0]>=x[:,:,1]-1e-11)
    thirds=path.reshape(n,3,50,5).mean(axis=2)
    np.testing.assert_allclose(x[:,:,[11,2,3]],thirds[:,:,[0,2,4]],atol=1e-11,rtol=0)
    np.testing.assert_allclose(x[:,:,10],x[:,:,11],atol=1e-11,rtol=0)
    np.testing.assert_allclose(x.mean(axis=1)[:,[2,3,9]],pre[:,[0,2,3]],atol=1e-11,rtol=0)
    pooled=x[:,:,14]
    np.testing.assert_allclose(pooled,pooled[:,:1].repeat(3,axis=1),atol=1e-11,rtol=0)
    scaled=x[:,:,[14,15]]*320
    np.testing.assert_allclose(scaled,np.rint(scaled),atol=1e-9,rtol=0)
    # The exact switching prior includes the branch which never resets.
    for t in range(1,4):
        gap=50*(x[:,:t,6]-x[:,:t,2]).sum(axis=1)
        assert np.all(gap<=-(50*t-1)*math.log(.98)+1e-9)
    # Marginal weights remain inside the 2% uniform mixing envelope.
    assert np.all((x[:,:,12]>=.01-1e-11)&(x[:,:,12]<=.99+1e-11))
    for j,d in enumerate(dev):
        if d==.5:
            np.testing.assert_allclose(x[:,j,8],x[:,j,3],atol=1e-11,rtol=0)


def assemble(data):
    cubes={}
    for m,a in product(MODELS,'LF'):
        for i,(p,n) in enumerate(SOURCES.items()):
            values=[]
            for s in SEEDS:
                v=data[m,s,a]
                d=v[f'diag{i}']
                assert len(d)==n
                validate(d,v[f'pre{i}'],v[f'path{i}'],v['devphase'])
                values.append(d)
            cube=np.stack(values)
            for j,period in enumerate(PERIODS):
                cubes[m,a,p,period]=cube[:,:,j] if j<3 else cube.mean(axis=2)
    print('Verified 180 diagnostic panels, prior timeseries, donor conservation and no-reset regret bounds.')
    return cubes


def intervals(deltas,starts,blocks):
    """Compute outer-product weights in chunks, using one common draw per comparison."""
    n,m,k=deltas.shape
    assert (n,m)==(starts.shape[1],blocks.shape[1])
    count=len(starts)
    assert count==len(blocks)
    theta=deltas.reshape(n*m,k)
    values=np.empty((count,k),dtype=float)
    for start in range(0,count,4096):
        part=slice(start,start+4096)
        weight=(starts[part,:,None]*blocks[part,None,:]).reshape(-1,n*m)
        values[part]=(weight@theta)/(n*m)
    return np.quantile(values,[TAIL,1-TAIL],axis=0,overwrite_input=True)


def table(filename,keys,count):
    with (ROOT/filename).open(newline='') as f:
        lines=list(csv.DictReader(f))
    ix={tuple(r[k] for k in keys):r for r in lines}
    assert count==len(ix)==len(lines)
    return ix


def scores(cubes):
    rows=table('scores.csv',('model','arm','source','period'),80)
    fields=('random','mean','own','half','pooled','phased','switch','rolling','dev','refit',
            'avg_share','own_share','switch_share','rolling_share','pooled_share','phase_share')
    for key,x in cubes.items():
        row=rows[key]
        expected=[math.fsum(x[:,:,i].ravel())/(x.shape[0]*x.shape[1]) for i in range(16)]
        np.testing.assert_allclose([float(row[name]) for name in fields],expected,
                                   atol=1e-12,rtol=1e-11,err_msg=str(key))
    print('Verified 80 score rows covering all ten losses and six shares.')


def tests(cubes):
    rows=table('tests.csv',('model','arm','source','period','test'),800)
    rng=np.random.default_rng(48605)
    draw=lambda n:rng.multinomial(n,[1/n]*n,200000).astype(float)
    seeds=draw(9)
    nominated={}
    for p,n in SOURCES.items():
        blocks=draw(n)
        for m,a in product(MODELS,'LF'):
            columns={}
            for period in PERIODS:
                x=cubes[m,a,p,period]
                for test,(left,right) in PAIRS.items():
                    columns[period,test]=x[:,:,left]-x[:,:,right]
            ci=intervals(np.stack(list(columns.values()),axis=-1),seeds,blocks)
            for j,((period,test),d) in enumerate(columns.items()):
                row=rows[m,a,p,period,test]
                lo,hi=ci[:,j]
                np.testing.assert_allclose([float(row[k]) for k in ('saving','lo','hi')],
                                           [d.mean(),lo,hi],rtol=1e-11,atol=1e-12,err_msg=str(row))
                wins=int(np.count_nonzero(d.sum(axis=1)>0))
                passed=bool(lo>0 and wins>=8)
                assert int(row['wins'])==wins and row['passed']==str(passed),row
                if period=='all' and test.endswith('Switch'):
                    nominated.setdefault((m,a),[]).append(passed)
    print('Verified all 800 signed comparisons, crossed intervals, favorable starts and decisions.')
    for key,flags in nominated.items():
        assert len(flags)==25
        print(*key,sum(flags),'of 25, qualifies',all(flags))


def synthetic():
    import dispersion
    import torch
    rng=np.random.default_rng(48607)
    c,n=rng.uniform(.0005,.99,(2,64,150))
    grid=np.linspace(0.,1.,11)
    def loss(w):
        return -np.log(c*(1-w)+n*w)
    prob=c[:,:,None]*(1-grid)+n[:,:,None]*grid
    ll=-np.log(prob)
    tensor=torch.tensor(np.column_stack((np.ones(c.size),n.ravel(),c.ravel())))
    dev=dispersion.development(tensor)
    phases=ll.reshape(64,3,50,11).sum(axis=2)
    np.testing.assert_array_equal(dev,grid[phases.sum(axis=0).argmin(axis=1)])
    # Fixed share as a Markov transition, and rolling probabilities as fresh products.
    transition=.98*np.eye(11)+.02/11
    post=np.full((64,11),1/11)
    roll=np.empty_like(c)
    own=np.empty_like(c)
    switch=np.empty_like(c)
    for t in range(150):
        for start,store in [(0,own),(max(0,t-16),roll)]:
            logs=-ll[:,start:t].sum(axis=1)
            likelihood=np.exp(logs-logs.max(axis=1,keepdims=True))
            store[:,t]=np.average(grid[None,:].repeat(64,0),axis=1,weights=likelihood)
        switch[:,t]=post@grid
        post=(post*prob[:,t])@transition
        post/=post.sum(axis=1,keepdims=True)
    s,r=dispersion.causal(c,n)
    np.testing.assert_allclose(s,switch,atol=1e-12,rtol=0)
    np.testing.assert_allclose(r,roll,atol=1e-12,rtol=0)
    alt=n.copy()
    alt[:32]=.4
    alt[32:,77:]=.2
    for q,u in zip(dispersion.causal(c,alt),(s,r)):
        np.testing.assert_array_equal(q[32:,:78],u[32:,:78])
    # Explicit row exclusions and independent first-minimum grid decisions.
    donors=np.array([[j for j in range(i//32*32,i//32*32+32) if j!=i] for i in range(64)])
    mean=own[donors].mean(axis=1)
    random=-np.log(c[:,None,:]*(1-own[donors])+n[:,None,:]*own[donors]).mean(axis=1)
    other=phases[donors].sum(axis=1)
    pooled=grid[other.sum(axis=1).argmin(axis=1)][:,None].repeat(150,axis=1)
    separate=grid[other.argmin(axis=2)].repeat(50,axis=1)
    ref=.38
    raw=np.stack([random,loss(mean),loss(own),loss(.5),loss(pooled),loss(separate),
                  loss(switch),loss(roll),loss(dev.repeat(50)),loss(ref),mean,own,
                  switch,roll,pooled,separate],axis=2)
    expected=raw.reshape(2,32,3,50,16).mean(axis=(1,3))
    actual=dispersion.compute(c,n,dev,ref)
    np.testing.assert_allclose(actual,expected,atol=1e-11,rtol=0)
    import record
    pre,path=record.record(tensor,torch.tensor([.44,ref],dtype=torch.double))
    validate(actual,pre,path,dev)
    for k in (32,48):
        d=rng.normal(size=(9,k,4))
        starts=rng.multinomial(9,[1/9]*9,120)
        blocks=rng.multinomial(k,[1/k]*k,120)
        direct=[d[np.repeat(np.arange(9),i)[:,None],np.repeat(np.arange(k),j)].mean(axis=(0,1))
                for i,j in zip(starts,blocks)]
        np.testing.assert_allclose(intervals(d,starts,blocks),np.quantile(direct,[TAIL,1-TAIL],axis=0))
    print('Synthetic transition, prefix edits, rolling, all 31 donors, grid fits and explicit crossed bootstrap passed.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    synthetic()
    cubes=assemble(verify())
    scores(cubes)
    tests(cubes)
