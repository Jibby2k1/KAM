from patch import *
from train import make,pooled
import numpy as np
from pieces import lengths,table

@t.no_grad()
def check():
 t.set_num_threads(1)
 for arm in ('dot','radial'):
  m=make(192,arm,31501,'cpu').eval()
  for source in ('newsfit','medfit'):
   data=np.load('../xradial-scale-v1/'+source+'.npy')[:3,:-1]
   x=t.tensor(data,dtype=t.long)
   c=t.tensor(lengths(data,table())>0)
   lag=t.zeros_like(c)
   lag[:,1:]=c[:,:-1]
   assert (lag!=c).any()
   for h,p in [(c,lag),(lag,c)]:
    H=input_vectors(m,x,h)
    P=input_vectors(m,x,p)
    raw=pooled(m,x,h.long()*2,5)
    sham=patch(m,H,H)
    swap=patch(m,H,P)
    t.testing.assert_close(raw,sham,atol=1e-5,rtol=1e-5)
    t.testing.assert_close(swap[h==p],raw[h==p],atol=1e-5,rtol=1e-5)
    for j in range(x.size(1)):
     actual=H.clone()
     actual[:,j]=P[:,j]
     expected=m.vocab(m.body(actual))[:,j]
     t.testing.assert_close(swap[:,j],expected,atol=1e-5,rtol=1e-5)
   print(arm,source,'both directions verified against 300 full forward passes of 3 prefixes each',flush=True)
check()
