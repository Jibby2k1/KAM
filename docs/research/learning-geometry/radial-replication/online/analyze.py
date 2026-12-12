import numpy as np
def bounds(d,docs,rng,nlimits):
 means=d.mean((1,2));orders=d.mean(1);seeds=d.mean(2)
 wins=(seeds>0).sum(1)
 lower=[]
 for z in (docs,seeds):
  n=z.shape[1]
  draws=np.concatenate([z[:,rng.integers(n,size=(200,n))].mean(2) for _ in range(100)],axis=1)
  lower.append(np.quantile(draws,.05/nlimits,axis=1))
 thresholds=np.array([.01]*len(d))
 if nlimits==40:thresholds[-1]=.001
 checks=(means>=thresholds)&(orders.min(1)>0)&(wins>=8)&(np.min(lower,0)>0)
 return np.column_stack([means,*lower,orders,wins,checks])
def results():
 a,b=np.random.default_rng(570214),np.random.default_rng(580212)
 r=np.load('aggregates.npz')
 for src in ['xsum','bills','arxiv','c4']:
  x=r[src+'_loss']
  y=np.stack([x[0],x[1],x[2:].mean(0)])
  d=r[src+'_fit'];docs=r[src+'_doc']
  np.testing.assert_allclose(d.mean((1,2)),docs.mean(1),atol=1e-11)
  yield src,(np.exp(y.mean((1,2))),bounds(d[:2],docs[:2],a,16),bounds(d[2:],docs[2:],b,40))
if __name__=='__main__':
 np.set_printoptions(suppress=True)
 for src,(ppl,g,h) in results():
  print(src,'original and protected by training and architecture')
  print(ppl[:,:,:2].round(4))
  print('PubMed safeguard: means, lower doc, lower seed, orders, wins, pass',g.round(6))
  print('news - mixed, med - mixed by arm, pooled dot - radial',h.round(6))
