import numpy as np
f=np.load('aggregate.npz')
z=f['held'];fit=f['fit'];joint=f['pairs']
rng=np.random.default_rng(82210)
s=rng.multinomial(9,np.ones(9)/9,size=20000)/9
w=rng.multinomial(64,np.ones(64)/64,size=20000)/64
print('model, representation, training, fit perfect, distinct perfect, paired perfect, paired accuracy, loss, tie accuracy, joint pairs')
for i in range(2):
 for j in range(2):
  for k in range(2):
   a=z[i,:,j,k,:,-1].mean((0,2))
   print(i,j,k,np.round([fit[i,:,j,k,-1,2].mean(),*a[:,2],a[1,0],a[1,1],a[1,3],joint[i,:,j,k,-1].mean()],5))
 for x,y in [(z[i,:,0,1],z[i,:,0,0]),(z[i,:,1,1],z[i,:,0,1])]:
  d=(x-y)[:,:,-1,:,2]
  r=np.einsum('bs,bf,skf->bk',s,w,d,optimize=True)
  lo=np.quantile(r,.05/8,axis=0)
  print('distinct and paired gains, lower bounds',d.mean((0,2)),lo,'pass',np.all(lo>[-.02,.10]) and x[:,1,-1,:,2].mean()>=.9)
 print('individual starts, paired test',z[i,:,:,:,1,-1,:,2].mean(-1).reshape(9,4).round(3))
