"""Signed residual from local to full attention. Requires the existing train.py."""
import torch as t
from train import score

def update(self,x):
    b,l,d=x.shape
    q,k,v=self.qkv(self.norm(x)).reshape(b,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)
    z=score(q,k,self.arm)
    near=z.masked_fill(self.near_mask[:l,:l],-t.inf).softmax(-1)@v
    mask=self.future if self.source=='full' else self.self_mask
    other=z.masked_fill(mask[:l,:l],-t.inf).softmax(-1)@v
    result=near+self.scale.tanh()[None,:,None,None]*(other-near)
    h=x+self.out(result.transpose(1,2).reshape(b,l,d))
    return h+self.ff(h)

def install(m,source):
    assert source in ('full','self')
    for block in m.body[:2]:
        a=block.future
        assert t.equal(a,t.ones_like(a).triu(1))
        block.register_buffer('near_mask',a|t.ones_like(a).tril(-3))
        block.register_buffer('self_mask',a|t.ones_like(a).tril(-1))
        block.scale=t.nn.Parameter(block.qkv.weight.new_zeros(3))
        block.source=source
        block.forward=update.__get__(block,type(block))
