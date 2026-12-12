import numpy as np
r=np.load('numpy-panel.npz')
n=r['n']
fits=r['fits']*1000
loss=fits.mean((0,1,2))
print('Events other entry exit continue',r['counts'])
print('Dot radial removed shuffled remove-first remove-second offset')
print('Full contributions',loss[:,:,0].round(4))
print('Totals',loss[:,:,0].sum(1).round(4),'PPL',np.exp(loss[:,:,0].sum(1)/1000).round(2))
print('Continuation full binary within',loss[:,3].round(4))
def contrasts(x):
 v=x[...,0].sum(-1)
 return np.stack([v[...,1]-v[...,4],v[...,0]-v[...,4],x[...,1,3,0]-x[...,4,3,0]],axis=-1)
z=contrasts(fits)
mu=z.mean((0,1,2))
seeds=z.mean((0,2));halves=z.mean((1,2))
groups=contrasts(r['groups'])*1000
np.testing.assert_allclose(groups.sum(0)/n.sum(),mu,atol=1e-10)
rng=np.random.default_rng(51822)
idx=rng.integers(len(n),size=(20000,len(n)))
draw=groups[idx].sum(1)/n[idx].sum(1,keepdims=True)
start=seeds[rng.integers(9,size=(20000,9))].mean(1)
bounds=np.array([np.quantile(v,.05/6,axis=0) for v in [draw,start]])
wins=(seeds>0).sum(0)
print('First layer gains over radial, dot, continuation over radial',mu,'samples',halves,'wins',wins,'bounds',bounds)
print('Pass',(mu>1)&(halves>0).all(0)&(wins>=8)&(bounds>0).all(0))
g=r['geom']
print('Odds shift (log), number per head, max reconstruction err', (g[...,0,:]/g[...,1,:]).mean((0,1,2)),g[0,0,0,:,1,:],g[...,2,:].max())
