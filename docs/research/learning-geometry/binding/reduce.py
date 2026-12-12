"""Paired crossed bootstrap and prespecified sham differences. Run in study directory."""
from pathlib import Path
from hashlib import sha256
import numpy as np
import json,sys
Q=('dot','silu')
T=('N','C','J')
A=(0,32,128,256,512)
R=('B','C','M')
def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()

def margins(z):
    a,b,c,d,e,f=np.moveaxis(z,-1,0)
    D=(a-b-c+d)/4
    H=(a-b-e+f)/4
    E=(-c+d+e-f)/4
    np.testing.assert_allclose(E,D-H,atol=1.e-12)
    correct=z[...,:4]*[1,-1,-1,1]>0
    return dict(D=D,H=H,E=E,complete=correct.all(-1),single=correct.mean(-1),
                **{f'view{i}':correct[...,i] for i in range(4)})

def crossed(x,groups,seed,draws=24000):
    """x is [contrast,seed,row]. Shares all resamples, including denominator."""
    k,s,n=x.shape
    labels,g=np.unique(groups,return_inverse=True)
    G=len(labels)
    assert len(g)==n
    rng=np.random.default_rng(seed)
    i=rng.integers(s,size=(draws,s),dtype=np.int64)
    j=rng.integers(G,size=(draws,G),dtype=np.int64)
    def counts(ix,m):
        return np.bincount((ix+m*np.arange(draws)[:,None]).ravel(),minlength=m*draws).reshape(draws,m)
    w=counts(i,s)
    b=counts(j,G)
    denom=s*(b@np.bincount(g))
    assert denom.min()>0
    sums=np.array([np.bincount(g,row) for row in x.reshape(-1,n)]).reshape(k*s,G)
    y=((sums@b.astype(float).T).reshape(k,s,draws)*w.T).sum(1)/denom
    for h in (0,draws//2,draws-1):
        pos=np.concatenate([np.flatnonzero(g==v) for v in j[h]])
        np.testing.assert_allclose(y[:,h],x[:,i[h]][:,:,pos].mean((1,2)),atol=1.e-12)
    return y

def decision(m,boot):
    lo,l,h,hi=np.quantile(boot,[.025/16,.025,.975,1-.025/16])
    v=m.mean(axis=1)
    result='positive' if lo>.01 and (v>0).sum()>=7 else 'negative' if hi<-.01 and (v<0).sum()>=7 else 'unresolved'
    return dict(mean=float(v.mean()),seeds=v.tolist(),nominal=[l,h],adjusted=[lo,hi],status=result)

def fixture():
    a=margins(np.array([[1,-1,-1,1,1,-1],[2,1,1,0,2,1],[0]*6,[1,-1,1,-1,-1,1]]))
    assert a['D'].tolist()==[1,0,0,0] and a['E'].tolist()==[1,0,0,-1]
    assert a['complete'].tolist()==[True,False,False,False]
    x=np.arange(120.).reshape(3,8,5)
    y=crossed(x,[1,1,4,7,7],128,101)
    np.testing.assert_allclose(np.diff(y,axis=0),40)
    for val,result in ((.011,'positive'),(-.011,'negative'),(.01,'unresolved'),(0,'unresolved')):
        assert decision(np.full((8,4),val),np.full(500,val))['status']==result
    print('Synthetic mixtures, signs, gates and crossed resampling passed.')

def panel(p,raw,seed):
    f=dict(np.load('selected_'+p+'.npz'))
    n=len(f['t'])
    assert raw.shape==(8,2,3,5,n,6,2) and np.isfinite(raw).all()
    x=f['inputs'][:,0,:]
    mask=(x==f['A'][:,None]) & (np.arange(128)[None,:]<f['t'][:,None])
    assert np.array_equal(mask.sum(1),f['n_slots'])
    C=np.stack([(mask[:,:-1] & (x[:,1:]==f[k][:,None])).sum(1)/f['n_slots'] for k in ['V','W']],1)
    assert C.min()>0 and C.max()<1
    L=np.stack([f['vote']==f[k][:,None] for k in ['V','W']],2).astype(float)
    assert (L[:,:,0]==[1,0,0,1,1,0]).all() and (L.sum(-1)==1).all()
    ancillary=mask[np.arange(n)[:,None],f['positions'][:,[0,1,4,5]]-1]
    assert tuple(ancillary.reshape(n,2,2).any(-1).sum(0))==((79,322) if p=='held' else (115,603))
    sets=dict(all=np.ones(n,bool),earlier=f['j_newer']==0,later=f['j_newer']==1,
              space=f['A']==32,nonspace=f['A']!=32,isolated=~ancillary.any(1))
    coverage={k:dict(rows=int(v.sum()),groups=len(np.unique(f['group'][v]))) for k,v in sets.items()}
    z=raw[...,0]-raw[...,1]
    def mix(law):
        a=.7*np.exp(raw)+.3*law
        return np.log(a[...,0])-np.log(a[...,1])
    B=margins(z)
    copies=margins(mix(C[:,None,:]))
    joint=margins(mix(.5*(C[:,None,:]+L)))
    gap={k:float((joint[k]-copies[k]).min()) for k in ('D','E')}
    assert min(gap.values())>0
    summary={}
    for read,ms in zip(R,(B,copies,joint)):
        summary[read]={}
        for sub,idx in sets.items():
            rows={m:arr[...,idx].mean(axis=(0,4)) for m,arr in ms.items()}
            summary[read][sub]={q+'_'+a:{m:v[i,j].tolist() for m,v in rows.items()}
                                for i,q in enumerate(Q) for j,a in enumerate(T)}
    tests={}
    for i,q in enumerate(Q):
        for j,a in enumerate(T):
            for m in ('D','E'):
                tests[q+'_'+a+'_'+m]=B[m][:,i,j,-1]-B[m][:,i,j,0]
    for q in Q:
        tests[q+'_J_vs_C']=tests[q+'_J_E']-tests[q+'_C_E']
    for a in ['N','J']:
        tests['silu_vs_dot_'+a]=tests['silu_'+a+'_E']-tests['dot_'+a+'_E']
    assert len(tests)==16
    y=crossed(np.stack(list(tests.values())),f['group'],seed)
    stats={k:decision(x,y[i]) for i,(k,x) in enumerate(tests.items())}
    passed=lambda k:stats[k]['status']=='positive'
    gates={}
    for model,row in summary['B']['all'].items():
        internal=all(passed(model+'_'+m) for m in ('D','E')) and all(summary['B'][s][model]['E'][-1]>0 for s in ('earlier','later','nonspace'))
        pct=row['complete']
        gates[model]=dict(response=internal,practical=internal and pct[-1]>=.05 and pct[-1]-pct[0]>=.02)
    inc={k:passed(k) and gates[q]['response'] for k,q in [('dot_J_vs_C','dot_J'),('silu_J_vs_C','silu_J'),
                                                        ('silu_vs_dot_N','silu_N'),('silu_vs_dot_J','silu_J')]}
    return dict(coverage=coverage,bootstrap=seed,minimum_external_increment=gap,tests=stats,gates=gates,increments=inc,summary=summary)

if __name__=='__main__':
    fixture()
    if sys.argv[1]=='--fixture':sys.exit(0)
    root=Path(sys.argv[1])
    result=dict(protocol=digest('PROTOCOL.md'),reducer=digest(__file__),ages=A,draws=24000,family=16,
                units='D H E are natural log odds. Accuracy is a fraction. Test effects subtract initialization.',
                panels='Opened Web and JOSS. Only Web is primary within this diagnostic.')
    for i in range(9):
        for line in (root/f'RESULT_{i}.sha256').read_text().splitlines():
            h,f=line.split()
            assert f in (f'cell_{i}.npz',f'log_{i}.json') and digest(root/f)==h
    for p,seed in [('held',83201),('joss',83202)]:
        rows=[np.load(root/f'cell_{i}.npz')[p] for i in range(9)]
        np.testing.assert_array_equal(rows[0],rows[-1])
        np.testing.assert_array_equal(rows[0][:,0,0],rows[0][:,1,0])
        r=panel(p,np.stack(rows[:-1]),seed)
        result[p]=r
        print(p,r['coverage'],r['increments'])
        for name,z in r['tests'].items():
            print('%-20s %+.6f [%+.6f, %+.6f] %s'%(name,z['mean'],*z['adjusted'],z['status']))
    Path('audit/AGG.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
