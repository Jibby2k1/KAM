import numpy as np
a=np.load('aggregate.npz')
n=a['counts'].sum(-1)
z=a['sums']
scores=z.sum(-2)/n[...,None]
rng=np.random.default_rng(38610)
s=rng.multinomial(9,np.ones(9)/9,size=20000)/9
w=rng.multinomial(64,np.ones(64)/64,size=20000)
print('all, eligible, other, repeat, same next, other next',n)
for i in range(2):
 print('model',i,'rows raw pooled sham, nll ppl accuracy')
 m=scores[i].mean(0)
 print(np.stack([m[:,:,0,0],np.exp(m[:,:,0,0]),m[:,:,0,1]],-1).round(5))
 for k in (0,2):
  d=z[i,:,k,:,0,:,0]-z[i,:,1,:,0,:,0]
  draws=np.einsum('bs,bf,spf->bp',s,w,d,optimize=True)/n[:,0]
  lo=np.quantile(draws,.05/16,axis=0)
  print(k,'minus pool all subsets', (m[k,:,:,0]-m[1,:,:,0]).round(6),'lo',lo,'wins',(d.sum(-1)>0).sum(0))
