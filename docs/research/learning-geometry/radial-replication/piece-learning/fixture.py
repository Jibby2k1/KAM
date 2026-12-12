from swap import *
from train import make,digest
from pieces import lengths,table
import numpy as np
from copy import deepcopy
t.set_num_threads(1)
x=t.tensor(np.load('../xradial-scale-v1/newsfit.npy')[:4],dtype=t.long)
mask=t.tensor(lengths(x[:,:-1].numpy(),table()))
for arm in ['dot','radial']:
 pair=[make(192,arm,31501,'cpu') for _ in range(2)]
 assert digest(pair[0].parameters())==digest(pair[1].parameters())
 with t.no_grad():
  pair[1].embed.weight.add_(.02*t.randn_like(pair[1].embed.weight))
  pair[1].vocab.weight.add_(.01*t.randn_like(pair[1].vocab.weight))
 before=[digest(m.parameters()) for m in pair]
 v=crossed(pair,x,mask)
 for i in range(2):
  for j in range(2):
   toy=deepcopy(pair[j])
   toy.embed.load_state_dict(pair[i].embed.state_dict())
   ref,_=score_patch(toy,x,mask)
   t.testing.assert_close(ref[...,0],v[i,j],rtol=0,atol=0)
 assert before==[digest(m.parameters()) for m in pair]
 p=(v[:,:,:,1]-v[:,:,:,0]).mean((2,3,4))
 c=credits(p)
 t.testing.assert_close(c[0]+c[1],p[0,0]-p[1,1])
 ids=t.arange(256)
 g=geometry(pair[0],ids)
 with t.no_grad():pair[0].embed.weight.copy_(t.roll(pair[0].embed.weight,7,1))
 t.testing.assert_close(g,geometry(pair[0],ids))
 print(arm,'self and cross swaps, immutable sources, credit sum, commuting shift verified')
