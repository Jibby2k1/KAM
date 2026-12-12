import numpy as np
x=np.load('prediction.npz')['x']
rng=np.random.default_rng(71210)
def ci(y):
 return np.quantile(y,[.05/16,1-.05/16],axis=0)
for i,p in enumerate(x):
 print(['News','PubMed'][i])
 avg=p.mean((0,1,4))*1000
 print('early/late by switch/recovery, mnat loss KL signed quad absolute error')
 print(avg.round(5))
 print('signed error', (avg[...,3]-avg[...,1]).round(5))
 print('absolute relative error %', (avg[...,4]/avg[...,1]*100).round(4))
 z=(p[:, :,0,1]-p[:,:,1,1]).mean(1)*1000
 b=rng.integers(32,size=(20000,32));s=rng.integers(9,size=(20000,9))
 print('gap by order',1000*(p[:,:,0,1]-p[:,:,1,1]).mean((0,2))[:,:3])
 print('early minus late',z.mean((0,1))[:3])
 for j in [1,2]:
  a=ci(z[:,:,j].mean(0)[b].mean(1));c=ci(z[:,:,j].mean(1)[s].mean(1))
  print(['','KL','linear'][j],a,c,'positive',min(a[0],c[0])>0)
