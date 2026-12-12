import numpy as np
rng=np.random.default_rng(51826)
def contrast(a):
 u,v=a[1]-a[0]
 return np.stack([u,v,u-v,a[0,0]-a[0,1],a[1,0]-a[1,1]],-1)*1000
for p in ['stdlib','numpy','xsum','bills','arxiv','c4','news','med']:
 r=np.load(p+'.npz');n=r['n']
 f=r['fits'].sum(-1)
 x=contrast(f.transpose(0,3,1,2));g=contrast(r['groups'])
 m=x.mean((0,1));sgn=np.sign(m)
 np.testing.assert_allclose(m,g.sum(0)/n.sum(),atol=1e-10)
 draws=[]
 for _ in range(100):
  idx=rng.integers(len(n),size=(200,len(n)))
  draws.append(g[idx].sum(1)/n[idx].sum(1,keepdims=True))
 starts=x.mean(1)[rng.integers(9,size=(20000,9))].mean(1)
 limits=np.array([np.quantile(a,[.025/80,1-.025/80],axis=0) for a in [np.concatenate(draws),starts]])
 wins=(x.mean(1)*sgn>0).sum(0)
 passed=(abs(m)>1)&(wins>=8)&(limits*sgn>0).all((0,1))&(x.mean(0)*sgn>0).all(0)
 print(p,'PPL',np.exp(f.mean((1,2))).ravel().round(2),'uni',np.exp(r['unigram']).round(2),'uni gap',np.diff(r['unigram']*1000).round(2))
 print('gaps',m.round(2),'wins',wins,'pass',passed)
 print('limits',limits.round(2),'frequency contributions',contrast(r['freq'])[:,:2].round(2))
 np.savez(p+'-scores.npz',m=m,limits=limits,wins=wins,passed=passed)
