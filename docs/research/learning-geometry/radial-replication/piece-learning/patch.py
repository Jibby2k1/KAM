import torch as t
from train import score

def input_vectors(m,x,mask):
 e=m.embed(x)
 before=t.roll(e,(1,38),(1,2))
 return t.where(mask[...,None],(e+before)/2**.5,e)+m.pos[:x.size(1)]

def qkv(block,x):
 b,l,d=x.shape
 return block.qkv(block.norm(x)).reshape(b,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)

def patch(m,history,current):
 # One independent counterfactual per position. Keep all previous positions on the history path.
 b,l,d=history.shape
 for block in m.body[:2]:
  _,k,v=qkv(block,history)
  q,own_k,own_v=qkv(block,current)
  z=score(q,k,block.arm)
  own=score(q,own_k,block.arm).diagonal(dim1=-2,dim2=-1)
  z.diagonal(dim1=-2,dim2=-1).copy_(own)
  a=z.masked_fill(block.future[:l,:l],-t.inf).softmax(-1)
  diag=a.diagonal(dim1=-2,dim2=-1).clone()
  a.diagonal(dim1=-2,dim2=-1).zero_()
  out=a@v+diag.unsqueeze(-1)*own_v
  r=current+block.out(out.transpose(1,2).reshape(b,l,d))
  current=r+block.ff(r)
  history=block(history)
 return m.vocab(m.body[2](current))
