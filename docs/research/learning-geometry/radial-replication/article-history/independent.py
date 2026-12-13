"""Check article calibration, replay integrity, direction algebra and paired inference."""
from pathlib import Path
from itertools import product
from hashlib import sha256
import csv
import math
import numpy as np

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'xpiecedispersion-v1'
MODELS=('dot','radial')
SOURCES={'wire':16,'reviews':16,'xsum':24,'arxiv':24,'c4':24}
SEEDS=range(46101,46110)
TESTS=('Slope','PoolHalf','PoolOwn','Phase','PartialPool','PartialOwn','PartialSham',
       'PartialHalf','PartialConst','PartialPhase','PartialDev')
TAIL=.025/220


def checked(path):
    hexdigest,name=Path(str(path)+'.sha256').read_text().split()
    assert sha256(path.read_bytes()).hexdigest()==hexdigest and Path(name).name==path.name
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def check_replay():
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
    assert {p.name for p in raw.glob('*.npz')}==names
    previous={'trace','init','head','coef','rows','devphase'}|{k+str(i) for i in range(5)
               for k in ('panel','bins','cross','pre','path','diag')}
    extra={k+str(i) for i in range(5) for k in ('episode','weight')}
    data={}
    for m,s,a in product(MODELS,SEEDS,'LF'):
        name=f'{m}-{s}-{a}.npz'
        old=checked(OLD/'receipts'/name)
        now=checked(raw/name)
        assert set(old)==previous and set(now)==previous|extra
        for k,v in old.items():
            assert now[k].dtype==v.dtype
            np.testing.assert_array_equal(now[k],v,err_msg=f'{name} {k}')
        assert now['rows'].shape==(2048,7) and now['trace'].shape==(7,)
        assert now['coef'].shape==(15,) and np.all((0<=now['coef'][:2])&(now['coef'][:2]<=1))
        data[m,s,a]=now
    print('Verified 36 exact training replays and 1296 prior fields, including coefficients and all panels.')
    return data


def partition():
    import history
    for i,(p,n) in enumerate(SOURCES.items()):
        size=n*64
        index=np.arange(size)
        seed=np.random.SeedSequence([48606,i])
        order=np.random.Generator(np.random.PCG64(seed)).permutation(index).reshape(n,64)
        x=index[:,None]*150+np.arange(150)
        a,b=history.arrange(x,-x,i)
        np.testing.assert_array_equal(a,x[order])
        np.testing.assert_array_equal(b,-a)
        calibration,scored=order[:,:32],order[:,32:]
        assert not np.intersect1d(calibration,scored).size
        np.testing.assert_array_equal(np.sort(order.ravel()),index)
        print(p,n,'episodes,',scored.size,'scored articles, partition SHA256',sha256(order.astype('<i8').tobytes()).hexdigest())


def validate(values,weights,prior):
    assert np.isfinite(values).all() and np.isfinite(weights).all()
    assert np.all((weights>=0)&(weights<=1))
    np.testing.assert_allclose(weights[:,0,:2],.5,atol=1e-12,rtol=0)
    phase=weights[:,:,2].reshape(-1,3,50)
    assert np.isin(phase,np.linspace(0.,1.,11)).all()
    assert np.all(phase==phase[:,:,:1])
    assert np.all(values[:,:8]>=0)
    pool,own,half,const,phased,partial,sham,dev,r,penalty,r2=values.T
    assert np.all(r>=-1) and np.all(r*r<=r2+1e-12)
    assert np.all((penalty>=-1e-12)&(penalty<=r2/8+1e-12))
    saving=pool-partial
    np.testing.assert_allclose(saving,r/4-penalty,rtol=0,atol=1e-11)
    # Convexity lower bound and Jensen upper bound for each episode.
    assert np.all(saving>=(pool-own)/4-1e-11)
    assert np.all(saving<=np.log1p(r/4)+1e-11)
    assert np.all(pool-own<=np.log1p(r)+1e-11)
    assert np.all(partial<=own+math.log(4)+1e-11)
    assert np.all(sham<=pool+math.log(4/3)+1e-11)
    assert np.all(own<=half+math.log(11)/150+1e-11)
    # Reordering articles leaves the combined all-article mean trajectory invariant.
    np.testing.assert_allclose(weights[:,:,:2].mean(axis=(0,2)),prior[:,:,0].mean(axis=0),atol=1e-11,rtol=0)
    assert np.all((weights[:,:,:2]**2).mean(axis=(0,2))<=prior[:,:,1].mean(axis=0)+1e-11)


def assemble(data):
    result={}
    for m,a,p in product(MODELS,'LF',SOURCES):
        i=list(SOURCES).index(p)
        n=SOURCES[p]
        rows=[]
        for s in SEEDS:
            rec=data[m,s,a]
            values,weights,prior=[rec[k+str(i)] for k in ('episode','weight','path')]
            assert values.shape==(n,11) and weights.shape==(n,150,3) and prior.shape==(2*n,150,5)
            validate(values,weights,prior)
            rows.append((values,weights))
        result[m,a,p]=tuple(np.stack(v) for v in zip(*rows))
    print('Verified 180 panels of episode decomposition, derivative bounds and archived trajectory conservation.')
    return result


def interval(d,starts,blocks):
    # Independent crossed empirical law with integer multiplicities.
    vals=np.einsum('ij,jk,ik->i',starts,d,blocks,optimize=True)/(9*d.shape[1])
    vals.sort()
    def at(q):
        pos=q*(len(vals)-1)
        j=int(pos)
        return vals[j]+(pos-j)*(vals[j+1]-vals[j])
    return at(TAIL),at(1-TAIL)


def table(name,keys,n):
    with (ROOT/name).open(newline='') as f:
        lines=list(csv.DictReader(f))
    rows={tuple(r[k] for k in keys):r for r in lines}
    assert len(rows)==len(lines)==n
    return rows


def scores(data):
    rows=table('scores.csv',('model','arm','source'),20)
    fields='pool own half const phase partial sham dev slope penalty second'.split()
    for key,(records,_) in data.items():
        by_column=[math.fsum(x.ravel())/x.size for x in records.transpose(2,0,1)]
        np.testing.assert_allclose([float(rows[key][label]) for label in fields],
                                   by_column,rtol=1e-11,atol=1e-12,err_msg=str(key))
    print('Verified 20 score rows including all losses, slope, penalty and second moment.')


def tests(data):
    rows=table('tests.csv',('model','arm','source','test'),220)
    rng=np.random.default_rng(48607)
    draw=lambda n:rng.multinomial(n,[1/n]*n,200000).astype(float)
    starts=draw(9)
    blocks={p:draw(n) for p,n in SOURCES.items()}
    decisions={}
    for (m,a,p),(records,_) in data.items():
        pool,own,half,const,phase,partial,sham,dev,r,penalty,r2=records.transpose(2,0,1)
        effects=[r,half-pool,own-pool,const-phase]+[ref-partial for ref in (pool,own,sham,half,const,phase,dev)]
        for test,delta in zip(TESTS,effects):
            row=rows[m,a,p,test]
            lo,hi=interval(delta,starts,blocks[p])
            np.testing.assert_allclose([float(row[c]) for c in ('saving','lo','hi')],
                                       [delta.mean(),lo,hi],rtol=1e-11,atol=1e-12,err_msg=str(row))
            leave=np.array([np.delete(delta,j,axis=1).mean() for j in range(delta.shape[1])])
            np.testing.assert_allclose([float(row[c]) for c in ('min_leave','max_leave','max_influence')],
                                       [leave.min(),leave.max(),np.max(abs(leave-delta.mean()))],
                                       rtol=1e-11,atol=1e-12,err_msg=str(row))
            wins=int((delta.sum(axis=1)>0).sum())
            passed=bool(wins>=8 and lo>0)
            assert int(row['wins'])==wins and row['passed']==str(passed),row
            if test.startswith('Partial'):
                decisions.setdefault((m,a),[]).append(passed)
    print('Verified 220 signed means, deletion ranges, influence maxima, paired intervals, favorable starts and gates.')
    for key,flags in decisions.items():
        assert len(flags)==35
        print(*key,sum(flags),'of 35, qualifies',all(flags))


def synthetic():
    import history
    import record
    import torch
    rng=np.random.default_rng(48609)
    c,n=rng.uniform(1e-6,.99,(2,192,150))
    grid=np.linspace(0,1,11)
    ll=-np.log(c[:,:,None]+(n-c)[:,:,None]*grid)
    prior=np.zeros_like(ll)
    prior[:,1:]=-np.cumsum(ll[:,:-1],axis=1)
    likelihood=np.exp(prior-prior.max(axis=2,keepdims=True))
    share=(likelihood@grid)/likelihood.sum(axis=2)
    order=np.random.default_rng([48606,2]).permutation(len(c)).reshape(-1,64)
    out=[]
    for episode in order:
        left,right=episode[:32],episode[32:]
        donor,own=share[left],share[right]
        pool=donor.mean(axis=0)
        per_phase=ll[left].reshape(32,3,50,11).sum(axis=(0,2))
        phased=np.repeat(grid[per_phase.argmin(axis=1)],50)
        constant=grid[per_phase.sum(axis=0).argmin()]
        def prob(a):
            return c[right]+a*(n[right]-c[right])
        r=(own-pool)*(n[right]-c[right])/prob(pool)
        risk=lambda a:-np.log(prob(a))
        penalty=r/4-(risk(pool)-risk(pool+(own-pool)/4))
        cols=[risk(pool),risk(own),risk(.5),risk(constant),risk(phased),
              risk(pool+(own-pool)/4),risk(pool+(donor-pool)/4),risk(.29),r,penalty,r*r]
        out.append([x.mean() for x in cols])
    episodes=history.arrange(c,n,2)
    val,path=history.compare(*episodes,.29)
    np.testing.assert_allclose(out,val,atol=1e-11,rtol=1e-11)
    v=torch.tensor(np.column_stack([c.ravel(),n.ravel(),c.ravel()]))
    _,old=record.record(v,torch.tensor([.3,.29],dtype=torch.double))
    validate(val,path,old)
    altered=episodes[1].copy()
    altered[0,32:,74:]=.012
    after,changed=history.compare(episodes[0],altered,.29)
    np.testing.assert_array_equal(path[:,:,[0,2]],changed[:,:,[0,2]])
    np.testing.assert_array_equal(path[:,:75],changed[:,:75])
    np.testing.assert_array_equal(val[1:],after[1:])
    for n in (16,24):
        d=rng.normal(size=(9,n))
        s=rng.multinomial(9,[1/9]*9,100)
        b=rng.multinomial(n,[1/n]*n,100)
        direct=[d[np.repeat(np.arange(9),i)[:,None],np.repeat(np.arange(n),j)].mean()
                for i,j in zip(s,b)]
        np.testing.assert_allclose(interval(d,s,b),np.quantile(direct,[TAIL,1-TAIL]))
    print('Synthetic calibration, grids, sham pairing, direction ratios, episode isolation, future edits and explicit crossed inference passed.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    synthetic()
    partition()
    cubes=assemble(check_replay())
    scores(cubes)
    tests(cubes)
