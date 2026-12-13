"""Local reach checks and same-anchor conditional comparisons."""
import torch as t
import numpy as np
from calibration import forward,fit
from masks import masks

def restrict(m):
 for block in m.body[:2]:
  block.future.logical_or_(t.ones_like(block.future).tril(-3))
  ids=t.arange(block.future.shape[0],device=block.future.device)
  delta=ids[:,None]-ids[None,:]
  assert t.equal(block.future,(delta<0)|(delta>2))

@t.no_grad()
def verify(model,panels,flags,local):
 m,probe,_=model
 synthetic=(t.arange(8*151,device=flags.device).reshape(8,151)*37+13)%2046
 tests=[synthetic]+[w[:8] for w,_ in panels]
 out=[]
 def logits(w):return forward(m,probe,w,masks(w[:,:-1],flags))[1]
 for w in tests:
  ref=logits(w)
  for i,width in [(9,9),(17,9),(68,9),(149,9),(12,6),(17,6),(68,6),(149,6)]:
   alt=w.clone()
   alt[:,:i+1-width]=(alt[:,:i+1-width]+733)%2046
   assert t.equal(w[:,i+1-width:],alt[:,i+1-width:])
   z=logits(alt)
   assert t.isfinite(z).all()
   if local:assert t.equal(ref[:,i:],z[:,i:])
   out.append((ref[:,i]-z[:,i]).abs().amax().item())
 assert local or min(out)>1e-6
 return out

def summarize(z,y,raw):
 truth=z.gather(-1,y[...,None])
 r=1+((z>truth)|((z==truth)&(t.arange(z.shape[-1],device=z.device)<y[...,None]))).sum(-1)
 loss=z.logsumexp(-1)-truth.squeeze(-1)
 return t.stack([loss if raw is None else raw,loss,(r==1).double(),r.double().log(),1/r.double()],-1).mean(1)

@t.no_grad()
def evaluate(models,prior,dev,panels,flags,weight):
 assert 0<=weight<=1
 audit=[verify(m,panels,flags,i>=3) for i,m in enumerate(models)]
 anchor=models[0]
 beta=np.array([m[2] for m in models])
 def z(model,w,a):return forward(model[0],model[1],w,a)[1].double()
 def measure(group,scales):
  blocks=[]
  for w,a in panels:
   for x,b in zip(w.split(32),a.split(32)):
    c=prior.lookup(x[:,:-1],t.zeros_like(x[:,0])).double()
    c=c/c.sum(-1,keepdim=True)
    d=(anchor[2]*z(anchor,x,b)).softmax(-1)
    y=x[:,1:]
    rows=[]
    for model,scale in zip(group,scales):
     q=z(model,x,b)
     raw=q.logsumexp(-1)-q.gather(-1,y[...,None]).squeeze(-1)
     logits=q*float(scale)
     p=(1-weight)*c+(0.5*weight)*(d+logits.softmax(-1))
     assert (p>0).all() and (p.sum(-1)-1).abs().max()<1e-11
     rows.append(t.stack([summarize(logits,y,raw),summarize(p.log(),y,None)]))
    blocks.append(t.stack(rows,1))
  return t.cat(blocks,2).cpu().numpy()
 normal=measure(models[1:],beta[1:])
 for model in models[1:3]:
  restrict(model[0])
  audit.append(verify(model,panels,flags,True))
 recal=np.stack([fit(m,h,dev) for m,h,_ in models[1:3]])
 cut=measure(models[1:3]*2,[*beta[1:3],*recal[:,0]])
 return dict(scores=np.concatenate([normal,cut],1).reshape(2,4,2,-1,5),
             beta=beta,refit=recal,weight=weight,audit=np.array(audit))
