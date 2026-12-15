import numpy as np
def weights(j,index,curves):
 own=curves[j,index]
 def unpack(c):return c[...,6:].reshape(2,3,16,2,2)
 def axes(c):
  x=c[...,:4].reshape(2,3,16,2,2).astype(float)
  return x/np.linalg.norm(x,axis=-1,keepdims=True)
 def match(c):
  dots=(axes(own)@axes(c).swapaxes(-2,-1))**2
  return (dots[...,0,1]+dots[...,1,0])>(dots[...,0,0]+dots[...,1,1])
 def flip(c,z):
  w=unpack(c)
  return np.where(z[...,None,None],w[...,::-1],w)
 donor=curves[j^1,index];other=curves[((j+2)%32)^1,index]
 m=match(donor);n=match(other)
 out=dict(order=unpack(donor),match=flip(donor,m),reverse=flip(donor,~m),tied=np.broadcast_to(unpack(donor).mean(-1,keepdims=True),unpack(donor).shape),other=flip(other,n),otherReverse=flip(other,~n))
 rng=np.random.default_rng(972615+index+2*j)
 for k in range(4):
  z=np.array([[rng.permutation(row) for row in layer] for layer in m])
  assert np.array_equal(z.sum(-1),m.sum(-1))
  out['sham'+str(k)]=flip(donor,z)
 for k,x in out.items():
  if k!='tied':
   np.testing.assert_array_equal(x.sum(-1),unpack(other if k.startswith('other') else donor).sum(-1))
 return {k:x.reshape(2,3,16,4).copy() for k,x in out.items()},m
