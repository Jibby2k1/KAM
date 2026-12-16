import math,hashlib
import torch as t
import torch.nn as nn
import torch.nn.functional as f

class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.norm=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d)
        self.out=nn.Linear(d,d)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))
        self.register_buffer("future",t.ones(128,128,dtype=t.bool).triu(1))
    def forward(self,x):
        B,L,d=x.shape
        q,k,v=self.qkv(self.norm(x)).reshape(B,L,3,3,d//3).permute(2,0,3,1,4).unbind(0)
        z=(q@k.transpose(-1,-2))/math.sqrt(d//3)
        a=z.masked_fill(self.future[:L,:L],-t.inf).softmax(-1)
        h=x+self.out((a@v).transpose(1,2).reshape(B,L,d))
        return h+self.ff(h)

class Decoder(nn.Module):
    def __init__(self,d=96,V=2046):
        super().__init__()
        self.embed=nn.Embedding(V,d)
        self.pos=nn.Parameter(t.randn(128,d)*.2)
        self.body=nn.Sequential(Block(d),Block(d),nn.LayerNorm(d))
        self.vocab=nn.Linear(d,V)
    def forward(self,x):
        h=self.body(self.embed(x)+self.pos[:x.size(1)])
        return self.vocab(h),h

class Fast(Block):
 def forward(self,x):
  B,L,d=x.shape
  q,k,v=self.qkv(self.norm(x)).reshape(B,L,3,3,d//3).permute(2,0,3,1,4).unbind(0)
  z=f.scaled_dot_product_attention(q,k,v,is_causal=True)
  h=x+self.out(z.transpose(1,2).reshape(B,L,d))
  return h+self.ff(h)
