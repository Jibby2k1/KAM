"""Independent scalar and paired-inference audit. Source study is read-only."""
from pathlib import Path
import ast, csv, hashlib, io, sys
import numpy as np

if not __debug__:raise RuntimeError('Enable assertions')
ROOT=Path(__file__).resolve().parent.parent/'xpieceblendbound-v1'
ARCH=('dot','radial')
PANELS=('rfc','cordis')
POLICIES=('direct','rolled','ordinary') # original storage
DEP=('dev','fixed')
METRICS=('cal','logrank','accuracy','mrr')
PAIRS=('ordinary-direct','rolled-direct','ordinary-rolled')
KEYS=[(f'{a}-{d}-{c}',m) for a in ARCH for d in DEP for c in PAIRS for m in METRICS[:3]]


def close(x,y,atol=1e-11):
    np.testing.assert_allclose(np.asarray(x,dtype=float),np.asarray(y,dtype=float),atol=atol,rtol=0)


def groups(panel):
    if panel=='rfc':return np.arange(1024)
    assert panel=='cordis'
    b=(ROOT.parent/'xpieceheadtransfer-v1/intake/fresh-group.npy').read_bytes()
    assert hashlib.sha256(b).hexdigest()=='b467a6cefa6ae752823f261acbf7e99d97a9ee0393dcef7e4746273c366338fe'
    g=np.load(io.BytesIO(b),allow_pickle=False)
    assert g.shape==(1024,) and set(g)==set(range(166))
    return g


def certificate(z,points=()):
    # Only bracket values and derivatives are retained. Test signs and
    # convex consistency, without claiming to reconstruct missing logits.
    x,lower,upper,a,b,fa,fb,ga,gb=z
    assert np.isfinite(z).all() and 0<=a<=x<=b<=1
    if a==b:
        assert (a==0 and ga>=0) or (a==1 and gb<=0)
        assert fa==fb and ga==gb
    else:
        assert b-a==2.**-44 and ga<=0<=gb
        assert float(a*2**44).is_integer()
    assert x==(a if fa<=fb else b)
    assert upper==min(fa,fb) and 0<=upper-lower<1e-10
    close(lower,upper-max(-ga,gb)*(b-a),1e-13)
    for w,loss in [(a,fa),(b,fb),*points]:
        assert max(fa+ga*(w-a),fb+gb*(w-b))<=loss+1e-11
        assert loss>=lower-1e-11
    # Test that all sampled loss values are jointly consistent with convexity.
    loc=sorted([(a,fa),(b,fb),*points])
    for u,v in zip(loc,loc[1:]):
        if u[0]==v[0]:close(u[1],v[1])
    for (l,f),(m,g),(r,h) in zip(loc,loc[1:],loc[2:]):
        if l<r:assert g<=f+(h-f)*(m-l)/(r-l)+1e-11


def effects(x):
    # ... x scorer x deployment x stored rule x metric
    d,r,o=np.moveaxis(x[...,:3],-2,0)
    return (np.stack([o-d,r-d,o-r],-2)*[1,1,-1]).reshape(*x.shape[:-4],36)


def sample(x,groups,n=50000,chunk=256):
    # Reweight each individual document by sampled call frequency and
    # replicate fit indices explicitly. Subtract arm means after averaging.
    assert x.shape==(6,4,2,2,3,len(groups),4)
    rng=np.random.default_rng(52177)
    s,o=[rng.integers(k,size=(n,k),dtype=np.int64) for k in (6,4)]
    k=int(groups.max()+1)
    mat=np.ascontiguousarray(np.moveaxis(x[...,:3],-2,0).reshape(len(groups),-1))
    y=np.empty((n,36))
    for j in range(0,n,chunk):
        b=min(n-j,chunk)
        c=rng.integers(k,size=(b,k),dtype=np.int64)
        w=np.stack([np.bincount(v,minlength=k) for v in c])[:,groups]
        arm=((w/w.sum(1,keepdims=True))@mat).reshape(b,6,4,2,2,3,3)
        y[j:j+b]=effects(arm[np.arange(b)[:,None,None],s[j:j+b,:,None],o[j:j+b,None,:]].mean((1,2)))
    return y


def bounds(y):
    z=np.sort(y,axis=0)
    p=(len(z)-1)/2880
    i=int(p)
    return np.stack([v[i]+(p-i)*(v[i+1]-v[i]) for v in [z,z[::-1]]])


def decisions(cells,ci):
    out={}
    claims={}
    for a in ARCH:
        claims[a]={}
        for d in DEP:
            for c in PAIRS:
                name=f'{a}-{d}-{c}'
                def verdict(metrics):
                    ix=[KEYS.index((name,m)) for m in metrics]
                    for sign,limit in [(1,ci[0]),(-1,ci[1])]:
                        if np.min(sign*limit[ix])<=0:continue
                        v=sign*cells[:,:,ix]
                        if len(ix)==2 and v[:,:,0].mean()<.001:continue
                        if (v.mean(0)>0).all() and (v.mean(1)>0).all(axis=1).sum()>=5:return sign
                    return 0
                out[name]=(verdict(METRICS[:2]),verdict(['accuracy']))
            claims[a][d]=all(out[f'{a}-{d}-{e}'][0]==1 for e in PAIRS[:2])
    claims['both']={d:all(claims[a][d] for a in ARCH) for d in DEP}
    return out,claims


def npz(directory,i):
    path=directory/'receipts'/f'mix-{i}.npz'
    data=path.read_bytes()
    assert Path(str(path)+'.sha256').read_text().split()==[hashlib.sha256(data).hexdigest(),path.name]
    return np.load(io.BytesIO(data),allow_pickle=False)


def load():
    for line in (ROOT/'LOCAL.sha256').read_text().splitlines():
        h,file=line.split('  ',1)
        assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==h,file
    x={p:np.empty((6,4,2,2,3,1024,4)) for p in PANELS}
    rows={}
    for i in range(48):
        ix=i%6,i%24//6,i//24
        with npz(ROOT,i) as f:
            assert f['task']==i and f['choice'].shape==(3,9)
            dev=f['choice']
            for cert in dev:certificate(cert)
            close(f['cordis_half'],f['score'][4:],1e-10)
            with npz(ROOT.parent/'xpieceanchor-v1',i) as anchor,npz(ROOT.parent/'xpiececountmix-v1',i) as ordinary:
                close(f['rfc_half'][:2],anchor['score'][3:5],1e-10)
                close(f['rfc_half'][2],ordinary['score'][4],1e-10)
            for panel in PANELS:
                data=np.stack([f[panel],f[panel+'_half']])
                assert data.shape==(2,3,1024,4) and np.isfinite(data).all()
                ll,rank,acc,mrr=np.moveaxis(data,-1,0)
                assert (rank>=0).all() and (rank<=ll+1e-10).all() and (rank<=np.log(2046)+1e-10).all()
                assert (acc>=0).all() and (mrr<=1).all() and (acc<=mrr+1e-10).all()
                close(acc*150,np.rint(acc*150))
                x[panel][ix]=data
                oracle=f[panel+'_oracle']
                assert oracle.shape==(3,9)
                for j,rule in enumerate(POLICIES):
                    key=(panel,ARCH[ix[2]],str(50411+ix[0]),str(ix[1]),rule)
                    tuned,fixed=ll[:,j].mean(-1)
                    certificate(oracle[j],[(dev[j,0],tuned),(.5,fixed)])
                    rows[key]=dict(dev_weight=dev[j,0],oracle_weight=oracle[j,0],oracle_lo=oracle[j,1],oracle_hi=oracle[j,2],
                                   fixed=fixed,dev=tuned,vs_fixed=oracle[2,1]-fixed,vs_dev=oracle[2,1]-tuned)
    assert len(rows)==288
    print('Checked 48 mixture receipts, original fixed controls, 144 dev and 288 panel brackets.')
    return x,rows

def read(name,fields,n):
    with (ROOT/(name+'.csv')).open() as f:rows=list(csv.DictReader(f))
    index={tuple(r[k] for k in fields.split()):r for r in rows}
    assert len(index)==len(rows)==n
    return index


def verify(panel,x):
    tests=read(panel+'_tests','contrast metric',36)
    pairs=read(panel+'_contrasts','contrast metric seed order',864)
    margins=read(panel+'_margins','contrast metric axis index',360)
    cells=read(panel+'_cells','arch variant seed order',288)
    scores=read(panel+'_scores','arch variant',12)
    means=x.mean(-2)
    for a,d,j in np.ndindex(2,2,3):
        k=(ARCH[a],DEP[d]+POLICIES[j].title())
        def check(r,v):
            close([r[m] for m in METRICS],v)
            close(np.log(float(r['ppl'])),v[0])
        check(scores[k],means[:,:,a,d,j].mean((0,1)))
        for s,o in np.ndindex(6,4):
            check(cells[k+(str(50411+s),str(o))],means[s,o,a,d,j])
    # Match row-contiguous reductions for signs of floating-point ties.
    docs=np.ascontiguousarray(effects(np.moveaxis(x,-2,2)).transpose(3,0,1,2))
    estimates=docs.mean(-1).transpose(1,2,0)
    exact=estimates.copy()
    exact[...,2::3]=np.rint(docs[2::3]*150).sum(-1).transpose(1,2,0)/(150*1024)
    close(exact,estimates)
    print(panel,'numerically nonzero, exactly tied top-one cells',np.count_nonzero((estimates!=0)&(exact==0)))
    close(estimates,effects(means))
    close([tests[key]['estimate'] for key in KEYS],estimates.mean((0,1)))
    for s,o in np.ndindex(6,4):
        close([pairs[k+(str(50411+s),str(o))]['estimate'] for k in KEYS],estimates[s,o])
    for label,vals in [('start',estimates.mean(1)),('order',estimates.mean(0)),('cell',estimates.reshape(24,36))]:
        if label!='cell':
            for j,v in enumerate(vals):close([margins[k+(label,str(j))]['estimate'] for k in KEYS],v)
        for word,d in [('positive',1),('negative',-1)]:
            close([tests[k][word+'_'+label+'s'] for k in KEYS],(vals*d>0).sum(0))
    ci=bounds(sample(x,groups(panel)))
    archived=np.array([[float(tests[k][col]) for k in KEYS] for col in ('lo','hi')])
    close(ci,archived)
    print(panel,'36 estimates, 72 adjusted endpoints, max discrepancy',abs(ci-archived).max())
    out,claims=decisions(estimates,ci)
    assert decisions(exact,ci)==(out,claims)
    for j,(label,m) in enumerate(KEYS):
        if m=='cal' and '-dev-' in label:
            print(label,'NLL %+.7f [%+.7f,%+.7f] log rank %+.7f [%+.7f,%+.7f]'%(estimates[:,:,j].mean(),*ci[:,j],estimates[:,:,j+1].mean(),*ci[:,j+1]),out[label])
    return out,claims


def audit():
    lines=(ROOT/'decision.log').read_text().splitlines()
    assert len(lines)==11 and lines[-1].startswith('Hindsight comparison cordis radial vs_dev ')
    data,cert=load()
    published=read('certificates','panel arch seed order rule',288)
    for key,v in cert.items():close([published[key][col] for col in v],list(v.values()))
    passed=True
    for panel in PANELS:
        out,claims=verify(panel,data[panel])
        recorded=next(line for line in lines if line.startswith(panel+' '))[len(panel)+1:]
        left,right=recorded.split('} {',1)
        assert out==ast.literal_eval(left+'}') and claims==ast.literal_eval('{'+right)
        passed &= claims['both']['dev']
        for a in ARCH:
            for kind in ('vs_fixed','vs_dev'):
                val=np.array([r[kind] for k,r in cert.items() if k[:2]==(panel,a) and k[-1]=='direct'])
                assert len(val)==24
                prefix=f'Hindsight comparison {panel} {a} {kind} '
                text=next(line for line in lines if line.startswith(prefix))[len(prefix):].split()
                close(text[:2],[val.min(),val.mean()])
                assert text[2]==str(val.min()>1e-7)
                print(prefix,'min %.7f mean %.7f pass %d/24'%(val.min(),val.mean(),(val>1e-7).sum()))
    assert f'Development control passed {passed}' in lines
    print('Verified all decisions. Development control passed',passed)
    print('Only bracket consistency is checkable from summaries. No token probability reconstruction.')


def self_test():
    rng=np.random.default_rng(919)
    # Analytic mixture: first target p=.8, c=.2 and second p=.2, c=.8.
    # Uniform mass on both targets gives optimal neural weight exactly .5.
    f=np.log(2.)
    certificate([.5-2**-44,f,f,.5-2**-44,.5,f,f,-1e-13,0.],[(.5,f),(.25,f+.06)])
    certificate([0,1,1,0,0,1,1,.1,.1])
    certificate([1,1,1,1,1,1,1,-.1,-.1])
    for row in [[0,1,1,0,0,1,1,-.1,-.1],[1,1,1,1,1,1,1,.1,.1],[.5,1,1,.5,.5+2**-44,1,1,.001,.1]]:
        try:certificate(row)
        except AssertionError:continue
        raise AssertionError('Invalid slope accepted')
    x=np.zeros((2,2,3,4))
    x[:]=np.array([[2,3,5],[5,4,7]])[...,None]*[1,.5,-.01,0]
    x[1]*=2
    v=effects(x)
    for i,(label,m) in enumerate(KEYS):
        a,d,pair=label.split('-',2)
        value={'dev':[3,1,2],'fixed':[2,-1,3]}[d][PAIRS.index(pair)]*(ARCH.index(a)+1)
        close(v[i],value*[1,.5,.01][METRICS.index(m)])
    pairs=np.broadcast_to(v,(6,4,36)).copy()
    ci=np.stack([v,v])
    assert decisions(pairs,ci)[1]['both']==dict(dev=True,fixed=False)
    pairs[0,:,0]=0
    pairs[1,:,1]=0
    assert not decisions(pairs,ci)[1]['both']['dev']
    data=rng.normal(size=(6,4,2,2,3,1024,4))
    n=9
    for panel in PANELS:
        g=groups(panel)
        ids=[np.flatnonzero(g==j) for j in range(int(g.max()+1))]
        stream=np.random.default_rng(52177)
        draws=[stream.integers(k,size=(n,k)) for k in [6,4,len(ids)]]
        literal=[]
        for s,o,c in zip(*draws):
            docs=np.concatenate([ids[j] for j in c])
            arm=data.take(s,0).take(o,1).take(docs,5).mean((0,1,5))
            literal.append(effects(arm))
        for size in [1,4,n]:
            close(sample(data,g,n,size),literal)
        close(bounds(literal),np.quantile(literal,[.025/72,1-.025/72],axis=0))
    print('Synthetic checks passed for bracket signs, all effects, common starts, RFC and CORDIS paired draws and interpolation.')


if __name__=='__main__':
    self_test()
    if not sys.argv[1:]:audit()
    elif sys.argv[1:]!=['--self-test']:raise SystemExit('Expected --self-test or no arguments')
