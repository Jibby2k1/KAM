import numpy as np
rng=np.random.default_rng(51823)
def contrast(v):
 a,b,c,d=v
 return np.stack([d-a,(c+d-a-b)/2,(b+d-a-c)/2,d-c-b+a],axis=-1)
for key in ['stdlib','numpy']:
 r=np.load(key+'.npz');n=r['n']
 g=contrast(r['groups'].T)
 v=r['means'][...,0]
 y=contrast(v.sum(-1))
 print(key,'AA AB BA BB totals',v.sum(-1).mean((1,2)).round(2))
 print('Diagonal, news, med, interaction',y.mean((0,1)).round(3))
 print('continuation',contrast(v[...,3]).mean((0,1)).round(3))
 x=y[:,:,-1,:3]
 mu=x.mean((0,1))
 print('orders',x.mean(0).round(3),'positive starts',(x.mean(1)>0).sum(0))
 np.testing.assert_allclose(mu,g.sum(0)[:3]/n.sum(),atol=1e-10)
 i=rng.integers(len(n),size=(20000,len(n)))
 clusters=g[i,:3].sum(1)/n[i].sum(1,keepdims=True)
 starts=x.mean(1)[rng.integers(9,size=(20000,9))].mean(1)
 lo=np.array([np.quantile(b,.05/12,axis=0) for b in (clusters,starts)])
 print('lower limits',lo.round(3),'pass',(mu>1)&(x.mean(0)>0).all(0)&((x.mean(1)>0).sum(0)>=8)&(lo>0).all(0))
