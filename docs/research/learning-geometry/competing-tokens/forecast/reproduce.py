import numpy as np
from forecast import compute
data=np.load('cohorts.npz')
def load(i):
 a=data['measurements'][i]
 g=np.zeros((*a.shape[:-1],7))
 g[...,[0,1,3,5,6]]=a
 return g
if __name__=='__main__':
 for i,label in enumerate(['Replay','Replication']):
  g=load(i)
  r=compute(g)
  y=g[:,:,16:,: ,0,...,0].mean(-1)*1000
  floor=np.abs(y[...,1,:]-y[...,0,:]).mean((2,3,4))/2
  print(label,'floor',floor.mean(1))
  for k in ['mae','accuracy','signed']: print(k,r[k].mean((1,2)))
  print('bounds',r['lower'],'pass',r['passed'])
  print('positive starts',(r['point'][...,0].mean(2)>0).sum(1))
  if i==0:
   m=g[...,0,0]*1000
   diag=m[...,1,1]-m[...,0,0]
   equal=m[...,1,:]-m[...,0,:]
   print('forward selected',diag[1,1,:,:,0].mean(),equal[1,1,:,:,0].mean((0,1)))
   print('positive starts at both lengths',(equal[:,:,:,:,0].mean((2,3))>0).sum(1))
   e=g[1,1].mean((0,1,5))*1000
   print('even by direction and length',e[...,0])
   print('even by direction and length KL',e[...,1])
   print('selected symmetry',data['symmetry'][1,1])
