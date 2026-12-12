"""Reconstruct the inference mix on selected prefix edits. Run from the binding study."""
import hashlib,json,sys
from pathlib import Path
import numpy as np

def summary(positive,prior,L,C):
    # positive = true rule choice V on [0,3], W on [1,2]
    M=.5*(L+C[:,None,:])
    d=(M[...,0]-M[...,1])*positive
    u=(prior[...,1]-prior[...,0])*positive
    assert d.min()>0 and np.abs(u).max()<=1
    bound=np.maximum(0,u)/(d+np.maximum(0,u))
    mix=.7*prior+.3*M
    success=((mix[...,0]-mix[...,1])*positive)>0
    direct=.30*d>.70*u
    assert np.array_equal(success,direct)
    assert np.array_equal(success,(u<0)|(.30>bound))
    return ~success.all(-1),bound.max(-1)

def crossed(base,test,group,seed):
    # Condition on failure separately within every paired draw.
    rng=np.random.default_rng(seed)
    _,g=np.unique(group,return_inverse=True)
    G=int(g.max())+1
    s,n=base.shape
    B=10000
    i=rng.integers(s,size=(B,s))
    j=rng.integers(G,size=(B,G))
    def mult(v,k):return np.bincount((v+np.arange(B)[:,None]*k).ravel(),minlength=B*k).reshape(B,k)
    w,b=mult(i,s),mult(j,G)
    def res(x):
        z=np.array([np.bincount(g,weights=r) for r in x])
        return ((b@z.T)*w).sum(1)
    den=res(base)
    assert den.min()>0
    a=res(base&test)/den
    for idx in (0,137,9999):
        rows=np.concatenate([np.flatnonzero(g==r) for r in j[idx]])
        assert abs(a[idx]-(base&test)[i[idx]][:,rows].sum()/base[i[idx]][:,rows].sum())<1e-12
    return np.quantile(a,[.025,.975]).tolist()

def evaluate(key,seed,uni,totals,root):
    f=dict(np.load('selected_'+key+'.npz'))
    slots=(f['inputs'][:,0,:-1]==f['A'][:,None])&(np.arange(127)<f['t'][:,None])
    assert np.array_equal(slots.sum(1),f['n_slots'])
    C=np.stack([(slots & (f['inputs'][:,0,1:]==f[m][:,None])).sum(1)/slots.sum(1) for m in ('V','W')],1)
    L=np.stack([f['vote'][:,:4]==f[m][:,None] for m in ('V','W')],-1)
    positive=np.array([1,-1,-1,1])
    unigram=uni[np.stack([f['V'],f['W']],1)][:,None,:]
    selected=[np.exp(np.load(root/f'cell_{i}.npz')[key][:,:,-1,:,:4,:]) for i in range(9)]
    np.testing.assert_array_equal(selected[0],selected[-1])
    data=np.stack(selected[:8])
    out={}
    for qi,q in enumerate(('dot','silu')):
        for ti,t in enumerate(('N','C','J')):
            name=q+'_'+t
            p=data[:,qi,ti]
            fail,tau=summary(positive,p,L,C)
            assert abs((1-fail.mean())-totals[key]['summary']['M']['all'][name]['complete'][-1])<1e-13
            measures={}
            for kind,x in [('shared',p.mean(-2,keepdims=True)),('unigram',unigram),('uniform',np.full_like(unigram,1/2046))]:
                erased,_=summary(positive,x,L,C)
                erased=np.broadcast_to(erased,fail.shape)
                also=(erased&fail)
                m=dict(kept=int(also.sum()),removed=int((~erased&fail).sum()),introduced=int((erased&~fail).sum()),
                       persistence=float(also.sum()/fail.sum()),accuracy=float(1-erased.mean()))
                assert m['kept']+m['removed']==fail.sum()
                if kind=='uniform':assert erased.sum()==0
                if name=='dot_J':
                    m['interval']=crossed(fail,erased,f['group'],seed)
                    m['seed_rates']=(also.sum(1)/fail.sum(1)).tolist()
                measures[kind]=m
            stats={}
            for label,idx in [('all',f['A']>=0),('space',f['A']==32),('nonspace',f['A']!=32)]:
                values=tau[:,idx]
                stats[label]=dict(rows=int(idx.sum()),median=float(np.median(values)),p90=float(np.quantile(values,.9)),
                                  failures=int(fail[:,idx].sum()),complete=float(1-fail[:,idx].mean()))
            out[name]=dict(failed=int(fail.sum()),trials=int(fail.size),threshold=stats,controls=measures)
    return out

if __name__=='__main__':
    root=Path(sys.argv[1])
    assert json.loads(Path('audit/receipts.json').read_bytes())['allow_reduction']
    totals=json.loads(Path('audit/AGG.json').read_bytes())
    n=np.bincount(np.load('fit.npy')[:,1:].ravel(),minlength=2046)
    assert len(n)==2046 and n.sum()==2097152
    uni=(n+.5)/(n.sum()+1023.)
    result=dict(plan=hashlib.sha256(Path('audit/competition/PLAN.md').read_bytes()).hexdigest(),draws=10000)
    for k,seed in [('held',83301),('joss',83302)]:
        result[k]=evaluate(k,seed,uni,totals,root)
        x=result[k]['dot_J']
        print(k,x['threshold'])
        for m,c in x['controls'].items():print(m,{k:v for k,v in c.items() if k!='seed_rates'})
    Path('audit/competition/competition.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
