import itertools
import numpy as np

def contributions(loss):
 """Last three axes index training, earlier context and current input. C=0 D=1."""
 assert loss.shape[-3:]==(2,2,2)
 out=np.zeros(loss.shape[:-3]+(3,),dtype=float)
 for perm in itertools.permutations(range(3)):
  ix=[1,1,1]
  before=loss[(...,*ix)]
  for k in perm:
   ix[k]=0
   after=loss[(...,*ix)]
   out[...,k]+=(before-after)/6
   before=after
 np.testing.assert_allclose(out.sum(-1),loss[...,1,1,1]-loss[...,0,0,0],rtol=1e-10,atol=1e-10)
 return out

if __name__=='__main__':
 for mask in range(1,8):
  y=np.ones((2,2,2))
  for k in range(3):
   if (mask>>k)&1:
    y*=np.indices(y.shape)[k]
  np.testing.assert_allclose(contributions(y),[(mask>>k&1)/mask.bit_count() for k in range(3)])
 a=np.random.default_rng(13).normal(size=(9,64,2,2,2))
 np.testing.assert_allclose(contributions(a[...,::-1,::-1,::-1]),-contributions(a))
 print('All nonempty binary interaction bases and reversal symmetry verified')
