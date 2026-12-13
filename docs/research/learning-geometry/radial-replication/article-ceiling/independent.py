"""CPU verification of article-direction bounds, anchored replays and paired tests."""
from pathlib import Path
from itertools import product
from hashlib import sha256
import csv
import math
import numpy as np

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'xpiecehistory-v1'
MODELS=('dot','radial')
SOURCES={'wire':16,'reviews':16,'xsum':24,'arxiv':24,'c4':24}
SEEDS=range(46101,46110)
SETTINGS=list(product(('constant','thirds'),('raw','centered')))
TESTS=('Slope','Harm','Quarter','Sham','Veto')
TAIL=.025/400
THRESHOLD=.005


def checked(path):
    digest,name=Path(str(path)+'.sha256').read_text().split()
    assert sha256(path.read_bytes()).hexdigest()==digest and Path(name).name==path.name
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
    assert {p.name for p in raw.glob('*.npz')}==names
    oldkeys={'trace','init','head','coef','rows','devphase'}|{k+str(i) for i in range(5)
             for k in ('panel','bins','cross','pre','path','diag','episode','weight')}
    new={k+str(i) for i in range(5) for k in ('bound','common')}
    fits={}
    for m,s,a in product(MODELS,SEEDS,'LF'):
        name=f'{m}-{s}-{a}.npz'
        old=checked(OLD/'receipts'/name)
        now=checked(raw/name)
        assert set(old)==oldkeys and set(now)==oldkeys|new
        for k,v in old.items():
            assert now[k].dtype==v.dtype
            np.testing.assert_array_equal(now[k],v,err_msg=f'{name} {k}')
        assert now['rows'].shape==(2048,7) and now['trace'].shape==(7,)
        assert now['coef'].shape==(15,) and np.all((0<=now['coef'][:2])&(now['coef'][:2]<=1))
        fits[m,s,a]=now
    print('Verified all 36 histories, including 1656 archived replay fields.')
    return fits


def certificates(opt,slope,harm,quarter):
    b,value,upper,grad=opt.T
    assert np.all((0<=b)&(b<=1)) and np.all(value>=-1e-11)
    tangent=value-b*grad
    np.testing.assert_allclose(upper,np.maximum(tangent,tangent+grad),atol=1e-12,rtol=1e-11)
    gap=upper-value
    assert np.all((gap>=-1e-13)&(gap<1e-9))
    # A concave gain is below any tangent and has nonincreasing derivative.
    assert np.all(grad<=slope+1e-9)
    assert np.all(value<=b*slope+1e-9)
    for a,gain in ((0,0),(.25,quarter),(1,-harm)):
        assert np.all(gain<=tangent+a*grad+1e-9)
        assert np.all(gain<=upper+1e-9)
    assert np.all(quarter>=-.25*harm-1e-10)
    assert np.all(quarter<=np.log1p(.25*slope)+1e-10)
    assert np.all(-harm<=np.log1p(slope)+1e-10)
    inactive=b==0
    np.testing.assert_allclose(grad[inactive],slope[inactive],atol=1e-11,rtol=1e-11)
    np.testing.assert_allclose(value[inactive],0,atol=1e-11,rtol=0)
    np.testing.assert_allclose(value[b==1],-harm[b==1],atol=1e-10,rtol=0)


def validate(v,g,old,path,j):
    base,slope,harm,quarter,sham,clipped,size,loss=v[:,:8].T
    assert np.all(slope>-1) and np.all((base>0)&(loss>0)&(base+harm>0)&(loss+sham>0))
    assert np.all((clipped>=0)&(clipped<=1)&(size>=0)&(size<=1))
    np.testing.assert_allclose(clipped*4800,np.rint(clipped*4800),atol=1e-9,rtol=0)
    np.testing.assert_allclose(base,old[:,3+j//2],atol=1e-11,rtol=0)
    np.testing.assert_allclose(loss,base-quarter,atol=1e-11,rtol=0)
    if j%2==0:
        assert np.all(clipped==0)
        np.testing.assert_allclose(base+harm,old[:,1],atol=1e-11,rtol=0)
        if j==2:
            assert np.all(size+1e-11>=np.abs(path[:,:,1]-path[:,:,2]).mean(axis=1))
    else:
        assert np.all(size<=149/150+1e-11)
    certificates(v[:,8:],slope,harm,quarter)
    certificates(g[None,:],slope.mean(keepdims=True),harm.mean(keepdims=True),quarter.mean(keepdims=True))
    assert g[2]<=v[:,10].mean()+1e-9


def assemble(fits):
    output={}
    for m,a,p in product(MODELS,'LF',SOURCES):
        n=SOURCES[p]
        i=list(SOURCES).index(p)
        for s in SEEDS:
            z=fits[m,s,a]
            v,g,old,path=[z[k+str(i)] for k in ('bound','common','episode','weight')]
            assert v.shape==(4,n,12) and g.shape==(4,4)
            assert old.shape==(n,11) and path.shape==(n,150,3)
            assert np.isfinite(v).all() and np.isfinite(g).all()
            for j,(base,direction) in enumerate(SETTINGS):
                validate(v[j],g[j],old,path,j)
                output.setdefault((m,a,p,base,direction),[]).append((v[j],g[j]))
    print('Verified episode and source tangent bounds, archived loss anchors and quarter identities.')
    return {k:tuple(np.stack(col) for col in zip(*items)) for k,items in output.items()}


def interval(d,starts,episodes):
    values=np.einsum('ij,jk,ik->i',starts,d,episodes,optimize=True)/(9*d.shape[1])
    values.sort()
    def at(q):
        pos=q*(len(values)-1)
        j=int(pos)
        return values[j]+(pos-j)*(values[j+1]-values[j])
    return at(TAIL),at(1-TAIL)


def table(name,fields,count):
    with (ROOT/name).open(newline='') as f:
        lines=list(csv.DictReader(f))
    lookup={tuple(r[k] for k in fields):r for r in lines}
    assert len(lookup)==len(lines)==count
    return lookup


def scores(data):
    rows=table('scores.csv',('model','arm','source','base','direction'),80)
    fields='baseline slope harm saving sham clipped distance loss fraction oracle upper gradient shared shared_upper max_gap'.split()
    for key,(v,g) in data.items():
        avg=[math.fsum(col.ravel())/col.size for col in v.transpose(2,0,1)]
        avg.extend([math.fsum(g[:,k])/len(g) for k in (1,2)])
        avg.append(max(np.diff(g[:,1:3],axis=1).max(),np.diff(v[:,:,9:11],axis=2).max()))
        np.testing.assert_allclose([float(rows[key][field]) for field in fields],avg,atol=1e-12,rtol=1e-11,err_msg=str(key))
    print('Verified all 80 score rows including episode and shared optima and maximum certificate gaps.')


def tests(data):
    rows=table('tests.csv',('model','arm','source','base','direction','test'),400)
    rng=np.random.default_rng(48608)
    draw=lambda n:rng.multinomial(n,[1/n]*n,200000).astype(float)
    starts=draw(9)
    episodes={p:draw(n) for p,n in SOURCES.items()}
    summary={}
    for key,(v,g) in data.items():
        m,a,p,b,d=key
        flags=summary.setdefault((m,a,b,d),{k:[] for k in TESTS})
        diffs=[v[:,:,1],v[:,:,2],v[:,:,3],v[:,:,4],THRESHOLD-v[:,:,10]]
        for test,delta in zip(TESTS,diffs):
            row=rows[(*key,test)]
            lo,hi=interval(delta,starts,episodes[p])
            np.testing.assert_allclose([float(row[c]) for c in ('saving','lo','hi')],
                                       [delta.mean(),lo,hi],rtol=1e-11,atol=1e-12,err_msg=str(row))
            wins=int((delta.sum(axis=1)>0).sum())
            passed=bool(wins>=8 and lo>0)
            assert int(row['wins'])==wins and row['passed']==str(passed),row
            flags[test].append(passed)
    print('Verified all 400 signed contrasts, crossed intervals, starts and decisions.')
    assert len(summary)==16 and all(len(v)==5 for f in summary.values() for v in f.values())
    print('Configurations with at least one veto',sum(any(f['Veto']) for f in summary.values()),'of 16')
    print('Configurations passing both quarter comparisons on all sources',sum(all(f['Quarter']+f['Sham']) for f in summary.values()))


def synthetic():
    import ceiling
    from history import compare
    rng=np.random.default_rng(48602)
    # Independent closed solutions for boundary and interior optima.
    a=np.array([[0.,0.],[2.,1.],[-.4,-.8],[3.,-.8],[.4,-.35]])
    exact=np.array([0.,1.,0.,(3-.8)/(2*3*.8),(.4-.35)/(2*.4*.35)])
    opt=ceiling.optimize(a)
    np.testing.assert_allclose(opt[:,0],exact,atol=1e-10,rtol=0)
    np.testing.assert_allclose(opt[:,1],np.log1p(exact[:,None]*a).mean(1),atol=1e-11,rtol=0)
    c,n=rng.uniform(.001,.99,(2,3,64,150))
    n[0,:32]=.15*c[0,:32]
    c[1,:32]=.15*n[1,:32]
    v,g=ceiling.measures(c,n)
    assert np.any(v[1::2,:,5]>0)
    old,path=compare(c,n,.34)
    grid=np.linspace(0,1,11)
    ll=-np.log(c[...,None]+(n-c)[...,None]*grid)
    mass=np.ones((3,64,11))/11
    w=np.empty_like(c)
    for t in range(150):
        w[:,:,t]=mass@grid
        mass*=np.exp(-ll[:,:,t])
        mass/=mass.sum(axis=2,keepdims=True)
    costs=ll[:,:32].reshape(3,32,3,50,11).sum(axis=(1,3))
    constant=grid[costs.sum(axis=1).argmin(axis=1)][:,None,None]
    thirds=np.repeat(grid[costs.argmin(axis=2)],50,axis=1)[:,None,:]
    donor=w[:,:32]
    pool=donor.mean(axis=1,keepdims=True)
    for j,(base,direction) in enumerate(product((constant,thirds),('raw','centered'))):
        validate(v[j],g[j],old,path,j)
        def move(sub):
            if direction=='raw':
                return sub-base,np.zeros_like(sub,dtype=bool)
            delta=sub-pool
            return np.maximum(-base,np.minimum(delta,1-base)),(delta<-base)|(delta>1-base)
        own,clipped=move(w[:,32:])
        other,_=move(donor)
        x,y=c[:,32:],n[:,32:]
        initial=x+(y-x)*base
        def loss(change):
            return -np.log(initial+change*(y-x))
        ratio=own*(y-x)/initial
        direct=[loss(0),ratio,loss(own)-loss(0),loss(0)-loss(own/4),loss(other/4)-loss(own/4),
                clipped,np.abs(own),loss(own/4)]
        # The uniform initial posterior is exactly one half in every row.
        if direction=='centered':
            direct[5][:,:,0]=False
        np.testing.assert_allclose(v[j,:,:8],np.stack([u.mean((1,2)) for u in direct],axis=1),atol=1e-10,rtol=1e-11)
        for k,row in enumerate([*ratio,ratio]):
            b,val,upper,grad=v[j,k,8:] if k<len(ratio) else g[j]
            np.testing.assert_allclose([val,grad],[np.log1p(b*row).mean(),(row/(1+b*row)).mean()],atol=1e-10,rtol=1e-11)
            for point in np.linspace(0,1,101):
                assert np.log1p(point*row).mean()<=upper+1e-11
    for size in (16,24):
        d=rng.normal(size=(9,size))
        starts=rng.multinomial(9,[1/9]*9,100)
        blocks=rng.multinomial(size,[1/size]*size,100)
        ref=[d[np.repeat(np.arange(9),s)[:,None],np.repeat(np.arange(size),b)].mean() for s,b in zip(starts,blocks)]
        np.testing.assert_allclose(interval(d,starts,blocks),np.quantile(ref,[TAIL,1-TAIL]))
    print('Synthetic posteriors, sham endpoints, analytic optima, direct tangents, grid bounds and explicit crossed bootstrap passed.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    synthetic()
    cubes=assemble(verify())
    scores(cubes)
    tests(cubes)
