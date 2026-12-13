"""Cross-fitted full-vocabulary Witten–Bell distributions with dense/sparse rows."""
import numpy as np
import torch
V=2046
K=16
def build(w,scale=1):
 w=np.asarray(w,dtype=np.int64)
 x,y=w[:,:-1],w[:,1:]
 unigram=np.bincount(y.ravel(),minlength=V)+.5
 unigram/=unigram.sum()
 one=np.bincount((x*V+y).ravel(),minlength=V*V).reshape(V,V)
 n=one.sum(1);t=(one>0).sum(1)*scale
 base=(one+np.maximum(t,1)[:,None]*unigram)/np.maximum(n+t,1)[:,None]
 np.testing.assert_allclose(base.sum(1),1,rtol=1e-12)
 code=(x[:,:-1]*V+x[:,1:])*V+y[:,1:]
 ids,num=np.unique(code,return_counts=True)
 ctx,T=np.unique(ids//V,return_counts=True)
 N=np.add.reduceat(num,np.r_[0,T.cumsum()[:-1]])
 assert N.sum()==code.size
 # Context zero is reserved for empty history. Actual pair codes are shifted by one.
 index=np.zeros(V*V+1,np.int32);index[ctx+1]=np.arange(1,len(ctx)+1)
 mix=np.r_[1.,scale*T/(N+scale*T)].astype(np.float32)
 dense=np.zeros((1+(T>K).sum(),V),np.float32)
 ix=np.zeros(len(ctx)+1,np.int32)
 ix[1:][T>K]=np.arange(1,len(dense))
 col=np.zeros((len(ctx)+1,K),np.int32);val=np.zeros_like(col,dtype=np.float32)
 row=np.repeat(np.arange(1,len(ctx)+1),T)
 mask=ix[row]>0
 mass=num/(N+scale*T)[row-1]
 dense[ix[row[mask]],ids[mask]%V]=mass[mask]
 cold=row[~mask]
 offset=np.flatnonzero(~mask)-(T.cumsum()-T)[cold-1]
 col[cold,offset]=ids[~mask]%V
 val[cold,offset]=mass[~mask]
 return dict(base=base.astype(np.float32),index=index,mix=mix,ix=ix,dense=dense,col=col,val=val)

class Prior:
 def __init__(self,banks,device):
  self.device=device
  self.data={};k0=0;k1=0;pieces=[]
  for r in banks:
   rec={**r,'index':r['index']+k0,'ix':r['ix']+k1}
   pieces.append(rec)
   k0+=len(r['mix']);k1+=len(r['dense'])
  for k in pieces[0]:
   method=np.stack if k in ['base','index'] else np.concatenate
   self.data[k]=torch.as_tensor(method([r[k] for r in pieces]),device=device)
 @torch.no_grad()
 def lookup(self,x,fold,previous=None):
  d=self.data
  q=torch.zeros_like(x)
  q[:,1:]=1+x[:,:-1]*V+x[:,1:]
  if previous is not None:q=torch.where(previous<0,0,1+previous*V+x)
  f=fold[:,None].long()
  i=d['index'][f,q].long()
  p=d['base'][f,x]*d['mix'][i].unsqueeze(-1)
  p+=d['dense'][d['ix'][i].long()]
  p.scatter_add_(-1,d['col'][i].long(),d['val'][i])
  return p
