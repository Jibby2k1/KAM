import numpy as np
r=np.load('aggregate.npz')['z']
rng=np.random.default_rng(58172)
s=rng.multinomial(32,np.ones(32)/32,size=20000)/32
w=rng.multinomial(64,np.ones(64)/64,size=20000)/64
def test(x,y):
 d=(x-y)[...,:2]*[1,-1]
 t=np.einsum('bs,bf,sfk->bk',s,w,d,optimize=True)
 print('strict, loss saved',d.mean((0,1)),np.quantile(t,.05/8,axis=0))
for i in range(2):
 z=r[i]
 print('native, first, second, both, rotate both, rotate first, rotate second')
 print('strict, loss, accuracy, change')
 print(z.mean((0,2)).round(6))
 test(z[:,0],z[:,3])
 test(z[:,0 if i else 3],z[:,4])
 print('both minus additive changes',(z[:,3]-z[:,1]-z[:,2]+z[:,0]).mean((0,1)))
