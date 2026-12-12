import numpy as np
x=np.load('domain.npz')['x']
cost=np.load('frequency.npz')['cost']
for i in range(2):
 for j in range(2):
  d=cost[j,i]-cost[j,1-i]
  g=1000*(x[i,:,:,0,j]-x[i,:,:,1,j]).mean(1)
  lo,_,_,hi=np.split(np.argsort(d,kind='stable'),4)
  a,b=[g[:,idx].mean(1) for idx in [lo,hi]]
  print(i,j,'unigram',cost[j,i].mean(),'PPL',np.exp(cost[j,i].mean()),'mismatch',d.mean(),'savings low high',a.mean(),b.mean(),'low>high',sum(a>b),'uniform wins vs dot',sum(x[i,:,:,0,j].mean((0,1))>np.log(2046)))
