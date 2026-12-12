import os,json,sys,math
from pathlib import Path
import torch as t,numpy as np
import torch.nn.functional as F
from decoder import Decoder,Block,digest
panels=['fineweb','c4','arxiv','pubmed']
def alt(self,x):
 b,l,d=x.shape
 q,k,v=self.qkv(self.norm(x)).reshape(b,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)
 if self.arm=='silu':
  r=F.silu(q)
  q=r*(q.norm(dim=-1,keepdim=True)/r.norm(dim=-1,keepdim=True).clamp_min(1e-20))
 z=q@k.transpose(-1,-2)
 if self.arm=='radial':z=z-.5*k.square().sum(-1).unsqueeze(-2)
 a=(z/math.sqrt(d//3)).masked_fill(self.future[:l,:l],-t.inf).softmax(-1)
 h=x+self.out((a@v).transpose(1,2).reshape(b,l,d))
 return h+self.ff(h)
def make(arm,seed,dev):
 t.manual_seed(seed);m=Decoder().to(dev)
 for h in m.body:
  if isinstance(h,Block) and arm!='dot':
   h.arm=arm;h.forward=alt.__get__(h,Block)
 return m
