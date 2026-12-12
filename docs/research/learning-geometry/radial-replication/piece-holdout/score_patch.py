import torch as t
from torch.nn import functional as F
from patch import input_vectors,patch
from train import pooled

def metrics(logits,y):
 nll=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='none').view_as(y)
 return t.stack([nll,logits.argmax(-1)==y],-1)

@t.no_grad()
def score_patch(m,x,mask):
 y=x[:,1:]
 x=x[:,:-1]
 c=mask>0
 lag=t.zeros_like(c)
 lag[:,1:]=c[:,:-1]
 out=[]
 checks=[]
 for h,p in [(c,lag),(lag,c)]:
  H=input_vectors(m,x,h)
  P=input_vectors(m,x,p)
  base=metrics(pooled(m,x,h.long()*2,5),y)
  sham=metrics(patch(m,H,H),y)
  cross=metrics(patch(m,H,P),y)
  checks.extend([(base[...,0]-sham[...,0]).abs().max(),((base[...,0]-cross[...,0]).abs()*(h==p)).max()])
  out.append(t.stack([base,cross] if len(out)==0 else [cross,base]))
 values=t.stack(out)
 errors=t.stack(checks)
 assert values.isfinite().all() and errors.max()<=.0001,errors
 return values,errors
