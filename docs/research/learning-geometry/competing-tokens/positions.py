"""Recompute the registered per-position tests and descriptive controls."""
import numpy as np
def calculate():
 z=np.load('positions.npz')
 for j,(name,seed) in enumerate([('PubMed',18379),('News',51299)]):
  h=z['effects'][j]
  dif=h[...,1,0]-h[...,0,0]
  starts=dif.mean((2,3))
  blocks=dif.mean((1,3)).reshape(2,12,4,4).mean(2)
  idx=np.random.default_rng(seed).integers(12,size=(20000,12))
  low=np.quantile(blocks[:,idx].mean(2),.0125,axis=1)
  for i,arm in enumerate(['Dot','Radial']):
   print(name,arm,'KL',z['budget'][j,i].mean())
   for k in range(4):
    v=starts[i,:,k]
    print(k,'mean %.6f lower %.6f positive %d/9'%(v.mean(),low[i,k],sum(v>0)))
   if j:
    g=z['geometry'][i]
    actual=dif[i,...,1]
    linear=(g[...,1,0]-g[...,0,0])*1000
    sham=(g[...,1,2]-g[...,0,2])*1000
    rand=(g[...,1,1]-g[...,0,1])*1000
    for tag,u in zip(['actual','linear','remainder','sham','sham linear','sham remainder'],[actual,linear,actual-linear,sham,rand,sham-rand]):
     print(tag,'mean %.6f positive %d/9'%(u.mean(),sum(u.mean((1,2))>0)))
    print('correlation',np.corrcoef(actual.ravel(),linear.ravel())[0,1])
if __name__=='__main__': calculate()
