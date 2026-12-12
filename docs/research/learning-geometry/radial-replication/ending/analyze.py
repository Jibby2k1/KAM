import numpy as np
p=np.load('aggregate.npz')
z=p['success'].astype(float)[:,:,:,-1]
c=p['collision']
w=np.random.default_rng(75203)
s=w.multinomial(9,np.ones(9)/9,size=20000)/9
v=w.multinomial(32,np.ones(32)/32,size=20000)
out=[]
for before,after in [(False,True),(True,False),(False,False),(True,True)]:
 elig=(c[0]==before)&(c[1:3]==after)
 n=elig.sum(0)
 keep=n>0
 count=keep.reshape(32,-1).sum(1)
 ids=np.nonzero(keep)
 hits=(z[:,:,:,1:3]*elig).sum(3)/n.clip(1)
 print('before, after, queries, families',before,after,keep.sum(),(count>0).sum())
 cells=np.stack([z[:,:,:,0],z[:,:,:,3],hits],-1)
 mean=cells[:,:,:,keep,:].mean((1,3))
 print('rows dot, radial. shuffled then grouped. original, sham, intervention',mean.round(5))
 out.append(mean)
 d=(hits-z[:,:,:,3])*(1 if before else -1)
 t=(d[:,:,1]*keep).reshape(2,9,32,-1).sum(-1)
 assert (v@count>0).all()
 draws=np.einsum('bs,bf,asf->ba',s,v,t,optimize=True)/(v@count)[:,None]
 print('grouped oriented gain and intervals',t.sum(-1).mean(1)/keep.sum(),np.quantile(draws,[.00625,.99375],axis=0))
np.save('means.npy',out)
