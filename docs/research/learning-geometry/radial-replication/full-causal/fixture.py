"""Synthetic CPU checks, independent of training data and held scores."""
from itertools import product
import torch as t
from train import make, score
from residual import install
from context import assert_full
from calibration import forward
from masks import masks


def reference(block,x,rule):
    b,n,d=x.shape
    q,k,v=block.qkv(block.norm(x)).reshape(b,n,3,3,d//3).permute(2,0,3,1,4).unbind(0)
    after=t.arange(n)[None,:]>t.arange(n)[:,None]
    p=score(q,k,block.arm).masked_fill(after,-t.inf).softmax(-1)
    if rule:
        c=block.scale.tanh()[None,:,None,None]
        p=(1-c)*p+c*t.eye(n,dtype=x.dtype)
        if rule=='cc':
            p=p.clamp_min(0)
            p=p/p.sum(-1,keepdim=True)
    h=x+block.out((p@v).transpose(1,2).reshape(b,n,d))
    return h+block.ff(h)


def check(width,arch):
    x=t.randint(2046,(2,151))
    flags=t.randint(2,(2046,2)).bool()
    probe=t.nn.Linear(width,1).double()
    def logits(w):
        return forward(m,probe,w,masks(w[:,:-1],flags))[1].detach()
    for rule in (None,'ss','cc'):
        m=make(width,arch,50111,'cpu').double()
        m.flag=t.nn.Parameter(t.randn(width,dtype=t.double))
        if rule: install(m,rule)
        assert_full(m)
        if rule:t.testing.assert_close(logits(x),plain,rtol=0,atol=0)
        else:plain=logits(x)
        for block in m.body[:2]:
            if rule:
                with t.no_grad():block.scale.copy_(t.tensor([-.55,.22,-.09]))
            h=t.randn(2,150,width,dtype=t.double,requires_grad=True)
            actual=block(h)
            t.testing.assert_close(actual,reference(block,h,rule),atol=1e-12,rtol=1e-12)
            g=t.autograd.grad(actual[:,-1,0].sum(),h)[0]
            assert (g[:,0].norm(dim=-1)>1e-8).all()
        baseline=logits(x)
        y=x.clone()
        y[:,78:]=(y[:,78:]+1)%2046
        t.testing.assert_close(logits(y)[:,:78],baseline[:,:78],rtol=0,atol=0)
        y=x.clone()
        y[:,0]=(y[:,0]+1)%2046
        assert ((logits(y)[:,-1]-baseline[:,-1]).norm(dim=-1)>1e-8).all()


if __name__=='__main__':
    t.manual_seed(50399)
    t.set_num_threads(1)
    for width,arch in product((192,384),('dot','radial')):
        check(width,arch)
    print('All 12 configurations passed zero-gate agreement, dense reference, causal prefix and long-range influence checks.')
