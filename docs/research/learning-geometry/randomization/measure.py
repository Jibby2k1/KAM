"""Exact conditional nulls for the suffix reader. Run from the sealed study directory."""
from pathlib import Path
from math import comb,log,exp,fsum
from functools import lru_cache
from itertools import combinations
from collections import Counter
import hashlib,json
import numpy as np
from model import decode,probability
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
@lru_cache(None)
def hyp(n,h,k):
    d=comb(n,k)
    return [(i,comb(h,i)*comb(n-h,k-i)/d) for i in range(max(0,h+k-n),min(k,h)+1)]
def fixture():
    for n in range(1,10):
        for h in range(n+1):
            for k in range(1,n+1):
                law=Counter(sum(i<h for i in v) for v in combinations(range(n),k))
                assert {i:c/comb(n,k) for i,c in law.items()}==dict(hyp(n,h,k))
    assert abs(log(.5)-.5*(log(.25)+log(.75))-.5*log(4/3))<1e-12
    print('Exact subset fixtures passed')
def costs(row,t,p):
    slots=[j for j in range(t) if row[j]==row[t]]
    n=len(slots)
    if not n:return [-log(p)]*6+[0,0,0]
    for depth in (4,3,2,1):
        keep=[i for i,j in enumerate(slots) if j>=depth-1 and row[j-depth+1:j+1]==row[t-depth+1:t+1]]
        if keep:break
    k=len(keep)
    hit=[int(row[j+1]==row[t+1]) for j in slots]
    h=sum(hit)
    a=.30 if depth>1 else .08
    C=(1-a)*p+a*h/n
    v=-log(C)
    if k==n or h in (0,n):return [-log(p)]+[v]*5+[h,k,0]
    def q(i):return (1-a)*p+.5*a*(h/n+i/k)
    rotations=[sum(hit[(j+r)%n] for j in keep) for r in range(n)]
    assert sum(rotations)==h*k
    def meanloss(law):
        assert abs(fsum(w for i,w in law)-1)<1e-12
        assert abs(fsum(w*i for i,w in law)-h*k/n)<1e-11
        assert abs(fsum(w*q(i) for i,w in law)-C)<1e-12
        m=-fsum(w*log(q(i)) for i,w in law)
        assert m>=v-1e-12 and abs(m-v-log(C/exp(-m)))<1e-12
        return m
    return [-log(p),v,-log(q(rotations[0])),-log(q(rotations[n//2])),
            meanloss([(i,c/n) for i,c in Counter(rotations).items()]),meanloss(hyp(n,h,k)),h,k,1]
def analyze(x,g,prior,seed,tables):
    x=x.astype(np.int64)
    assert x.shape==(len(g),129) and x.min()>=0 and x.max()<2046
    p=probability(tables,x[:,63:127],x[:,64:128],x[:,65:])
    out=np.array([costs(r,t,float(pr)) for row,ps in zip(x,p) for r in [row.tolist()] for t,pr in enumerate(ps,64)])
    B,C,M,S,R,U,h,k,active=out.T
    err=max(abs(val.mean()-prior['scores'][key]['nll']) for key,val in zip('BCMS',(B,C,M,S)))
    assert err<1e-7
    assert np.max(np.abs((C-M)[active==0]))==0
    assert np.min(R-C)>-1e-12 and np.min(U-C)>-1e-12
    f={'target':C-M,'half_vs_true':S-M,'half_vs_C':S-C}
    for key,y in [('cyclic',R),('subset',U)]:
        f[key+'_total']=y-M
        f[key+'_noise']=y-C
        f[key+'_noise_minus_target']=y-C-(C-M)
        f[key+'_half_excess']=S-y
    g=np.repeat(g,64)
    n=np.bincount(g)
    G=len(n)
    assert len(g)==prior['tokens'] and G==prior.get('groups',prior.get('families')) and min(n)>0
    z=np.stack(list(f.values()),axis=1)*1000
    groups=np.stack([np.bincount(g,weights=y) for y in z.T],axis=1)
    idx=np.random.default_rng(seed).integers(G,size=(12000,G))
    w=np.bincount((idx+G*np.arange(len(idx))[:,None]).ravel(),minlength=len(idx)*G).reshape(len(idx),G)
    draws=(w@ groups)/(w@n)[:,None]
    for i in [0,901,11999]:
        np.testing.assert_allclose(draws[i],groups[idx[i]].sum(0)/n[idx[i]].sum(),atol=1e-10)
    ci=np.quantile(draws,[.025,.975],axis=0)
    summary={key:dict(mean=float(z[:,i].mean()),interval=ci[:,i].tolist()) for i,key in enumerate(f)}
    parts={}
    for label,m in [('unsupported',h==0),('invariant_hit',(h>0)&(active==0)),('one',(active==1)&(k==1)),('several',(active==1)&(k>1))]:
        parts[label]=dict(tokens=int(m.sum()),contribution=dict(zip(f,z[m].sum(0)/len(g))))
    assert sum(m['tokens'] for m in parts.values())==len(g)
    shares={key:float((y-C).sum()/(y-M).sum()) for key,y in [('cyclic',R),('subset',U)]}
    return dict(tokens=len(g),groups=G,seed=seed,max_error=err,metrics=summary,parts=parts,noise_fraction=shares)
if __name__=='__main__':
    fixture()
    for l in Path('DESIGN.sha256').read_text().splitlines():
        h,s=l.split();assert sha(s)==h
    left=Path('../xcounttransfer-union-v1')
    right=Path('../xcountread-fresh-v2')
    assert sha(left/'two1.wb')=='5a19d8e303454d04af87b0c2c3df450d98c52389beeda295a47ef11089497932'
    assert sha(left/'test.npz')=='a1a32503a695586151d5f2b85e4ebb24551469a294b75440cd95670a20ef1965'
    assert sha(right/'held.npy')==read(right/'SEAL.json')['roles']['held']['sha256']
    tables=decode((left/'two1.wb').read_bytes())
    a=np.load(left/'test.npz')
    b=np.load(right/'held.npy')
    dst=Path('../../results')
    result=dict(design=sha('DESIGN.sha256'),source=sha(__file__),units='millinats per total token')
    for name,x,g,prior,seed in [('historical',a['x'],a['g'],read(dst/left.name/'aggregate.json'),94101),
            ('web',b,np.arange(len(b))//4,read(dst/right.name/'aggregate.json')['held'],94102)]:
        v=result[name]=analyze(x,g,prior,seed,tables)
        print(name,v['max_error'],v['noise_fraction'])
        for key,z in v['metrics'].items(): print(key,np.round([z['mean'],*z['interval']],4))
    Path('aggregate.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
