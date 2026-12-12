import numpy as np
def contrast(z):return (z[...,:2]-z[...,2:3])*1000
rng=np.random.default_rng(51829)
for p in ['scipy','sympy','pandas']:
 r=np.load(p+'-agg.npz');n=r['n']
 f=r['fits'];g=contrast(r['groups'])
 v=f.mean((0,1,2))
 x=contrast(f);m=x.mean((0,1,2));s=x.mean((0,2));wins=(s>0).sum(0)
 np.testing.assert_allclose(m,g.sum(0)/n.sum(),atol=1e-9)
 i=rng.integers(len(n),size=(20000,len(n)))
 docs=g[i].sum(1)/n[i].sum(1)[:,None,None]
 starts=s[rng.integers(9,size=(20000,9))].mean(1)
 lo=np.array([np.quantile(b,.05/24,axis=0) for b in [docs,starts]])
 j=n.argmax()
 print(p,'n',n.sum(),'PPL',np.exp(v[:,:4]).round(2),'BPB',(v[:,:4]*150*n.sum()/r['bytes']/np.log(2)).round(4))
 print('unigram A B dev',np.exp(r['uni']).round(2))
 print('gain',m.round(3),'wins',wins,'lower',lo.round(3))
 print('drop biggest',((g.sum(0)-g[j])/(n.sum()-n[j])).round(3))
 print('samples',x.mean((1,2)).round(3),'orders',x.mean((0,1)).round(3))
 print('pass',(m>1)&(wins>=8)&(lo>0).all(0)&(x.mean((1,2))>0).all(0)&(x.mean((0,1))>0).all(0))
 print('outside gain, alignment, KL, observed, expected, outside fraction',(v[:,4:]*1000).round(3))
 print('mixture gains',((v[:,0]-v[:,3])*1000).round(3))
print('strength by sample and architecture',r['alpha'].mean((1,2)))
