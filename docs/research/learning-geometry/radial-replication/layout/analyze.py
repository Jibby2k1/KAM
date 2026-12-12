import numpy as np
r=np.load('aggregate.npz')
counts=r['counts']
cost=r['cost'].mean((1,2))
gap=np.diff(cost,axis=1)[:,0]*1000
print('Counts',counts,'contribution by half',gap,'overall gap',gap.sum(-1))
print('Pooled contributions',gap.mean(0),'conditional',gap.mean(0)*counts.sum()/counts)
print('Input class vs layer, averaged over heads (key norm and query entropy)')
print(r['description'].mean((0,1,2,6)).round(3))
w=r['means'][...,None]
print('Absolute loss by arm, window and edit',w.mean((0,1,-1)))
g=w[:,:,1]-w[:,:,0]
print('Gap by half, window, edit',g.mean((1,-1)))
delta=g[:,:,:,:1]-g[:,:,:,1:]
print('Reduction by window and edit',delta.mean((0,1,4)))
z=delta[:,:,0]
print('Effects by start',z.mean((0,-1)))
s=z.mean(0)
m=s.mean((0,-1))
rng=np.random.default_rng(41711)
docs=np.concatenate([r['docs'][:,rng.integers(1346,size=(100,1346))].mean(2).T for _ in range(200)])
starts=s.mean(-1)[rng.integers(9,size=(20000,9))].mean(1)
lo=np.array([np.quantile(v,.0125,axis=0) for v in [docs,starts]])
print('Mean effects, paired lower limits (bills then starts)',m,lo)
print('Pass', (m>1)&((s.mean(-1)>0).sum(0)>=8)&(z.mean((1,3))>0).all(0)&(lo>0).all(0))
