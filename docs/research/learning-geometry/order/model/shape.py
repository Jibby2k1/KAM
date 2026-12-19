"""Decoder variants used by the relative preference experiment."""
import torch as t
import torch.nn as nn
from decoder import Decoder
modes='DP'
def model(seed):
    t.manual_seed(seed)
    a=Decoder(48,2046)
    assert sum(p.numel() for p in a.parameters())==261246
    return a
def adjust(z,mask,k,a):
    if k=='D':return z
    amp=t.tanh(a)[None,:,None,None]
    if k=='T':g=z
    elif k=='H':g=z.relu()
    else:
        assert k in 'CP'
        p=z.masked_fill(mask,-t.inf).softmax(-1)
        x=z-(p*z).sum(-1,True)
        g=x.relu()
        if k=='P':
            v=(p*x.square()).sum(-1,True)
            b=(p*g.square()).sum(-1,True)/v.clamp_min(1e-20)
            g=g-t.where(v>1e-20,b,0.)*x
    return z+amp*g
def forward(self,x):
    n,l,d=x.shape
    q,k,v=self.qkv(self.norm(x)).reshape(n,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)
    z=q@k.transpose(-1,-2)/4.
    mask=self.future[:l,:l]
    weights=adjust(z,mask,self.rule,self.amplitude).masked_fill(mask,-t.inf).softmax(-1)
    h=x+self.out((weights@v).transpose(1,2).reshape(n,l,d))
    return h+self.ff(h)
def network(seed,k):
    net=model(seed)
    if k=='D':return net
    assert k in modes
    for j in (0,1):
        layer=net.body[j]
        layer.amplitude=nn.Parameter(t.zeros(3))
        layer.rule=k
        layer.forward=forward.__get__(layer,type(layer))
    assert sum(v.numel() for v in net.parameters())==261252
    return net
