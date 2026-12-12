import numpy as np
rng=np.random.default_rng(51830)
def contrast(x):return (x[...,[1,4,5]]-x[...,[3,3,6]])*1000
for j,p in enumerate(['sklearn','matplotlib','torch','scipy','sympy','pandas']):
 r=np.load(p+'-agg.npz');n=r['n']
 f=r['fits']
 v=f.mean((0,1,2))[:,:7]
 print(p,'PPL',np.exp(v).round(2),'BPB',(v*150*n.sum()/r['bytes']/np.log(2)).round(3))
 x=contrast(f);s=x.mean((0,2));m=s.mean(0)
 print('mean',m.round(3))
 if j>=3:continue
 g=contrast(r['groups'])
 np.testing.assert_allclose(m,g.sum(0)/n.sum(),atol=1e-10)
 i=rng.integers(len(n),size=(20000,len(n)))
 docs=g[i].sum(1)/n[i].sum(1)[:,None,None]
 starts=s[rng.integers(9,size=(20000,9))].mean(1)
 lo=np.array([np.quantile(z,.05/36,axis=0) for z in [docs,starts]])
 wins=(s>0).sum(0);ix=n.argmax()
 print('drop largest',((g.sum(0)-g[ix])/(n.sum()-n[ix])).round(2))
 print('wins',wins,'limits',lo.round(3))
 print('pass',(m>1)&(wins>=8)&(lo>0).all(0)&(x.mean((1,2))>0).all(0)&(x.mean((0,1))>0).all(0))
print('development weights',r['beta'].mean((1,2)),r['beta'].min(),r['beta'].max())
