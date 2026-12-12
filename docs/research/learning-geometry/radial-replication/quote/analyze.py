import numpy as np
def contrast(v):return np.stack([v[0]-v[1],v[2]-v[1]],-1)
rng=np.random.default_rng(51828)
for p in ['stdlib','numpy','xsum','bills','arxiv','c4','news','med']:
 a=np.load(p+'.npz')
 f=a['fits']*1000
 y=f.mean((1,2))
 print(p,'PPL raw, treatment, control, bias',np.exp(y[:,:,0]/1000).ravel().round(2))
 print('total savings treatment/control/bias',(y[0,:,0]-y[1:,:,0]).round(2),'direct quote',(y[0,:,1]-y[1:,:,1]).round(2))
 if p not in ('stdlib','numpy'):continue
 x=contrast(f[...,0])
 g=contrast(a['groups'].transpose(0,2,1))*1000
 n=a['n'];m=x.mean((0,1))
 np.testing.assert_allclose(m,g.sum(0)/n.sum(),atol=1e-9)
 idx=rng.integers(len(n),size=(20000,len(n)))
 docs=g[idx].sum(1)/n[idx].sum(1)[:,None,None]
 starts=x.mean(1)[rng.integers(9,size=(20000,9))].mean(1)
 lo=np.array([np.quantile(b,.05/16,axis=0) for b in [docs,starts]])
 wins=(x.mean(1)>0).sum(0)
 threshold=np.stack([500*a['gap'],np.ones(2)],-1)
 print('gain vs raw and control',m,'orders',x.mean(0),'wins',wins,'limits',lo,'thresholds',threshold)
 print('pass',(m>threshold)&(x.mean(0)>0).all(0)&(wins>=8)&(lo>0).all(0))
