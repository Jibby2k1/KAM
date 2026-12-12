from reproduce import load,compute
import numpy as np
for i in range(2):
 g=load(i)
 h=g[:,:,16:,:,0].mean(-2)
 costs=h[...,6]
 y=h[...,0]
 actual=g[:,:,16:,:,0,:,:,0,0]
 def order(x):return .5+.5*np.sign(x[...,1,:]-x[...,0,:])*np.sign(costs[...,1,:]-costs[...,0,:])
 print('cohort',i)
 for field,t in [('reflected',y),('forward',actual)]:
  v=order(t)
  print(field,'by history',v.mean((1,2,4)))
  print(field,'mean',v.mean((1,2,3,4)),'per-start minimum',v.mean((2,3,4)).min(1))
  p=t[...,1,:]-t[...,0,:]
  print('always alternatives more costly',(.5+.5*np.sign(p)).mean((1,2,3,4)))
  print('previous KL chooses alternatives as more costly',(.5+.5*np.sign(costs[...,1,:]-costs[...,0,:])).mean((1,2,3,4)))
  print('gain vs mean from choosing smaller previous KL',(.5*p*np.sign(costs[...,1,:]-costs[...,0,:])).mean((1,2,3,4))*1e3)
  print('loss vs always confidence',np.where(costs[...,1,:]<costs[...,0,:],p,0).mean((1,2,3,4))*1e3)
