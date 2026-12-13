"""Synthetic independent per-query replacement, causality and pairing checks."""
import torch as t
from train import make
from masks import masks
from context import install_prior
from distant import edited,predict
from calibration import forward


def direct(block,x,mode,head):
    n,l,d=x.shape
    q,k,v=block.qkv(block.norm(x)).reshape(n,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)
    logits=q@k.transpose(-1,-2)
    if block.arm=='radial':logits-=k.square().sum(-1)[:,:,None,:]/2
    logits=logits/(d//3)**.5+block.range_bias[:l,:l]
    outs=[]
    for j in range(l):
        left=max(0,j-2) if mode=='suppress' else 0
        weights=logits[:,:,j,left:j+1].softmax(-1)
        values=v[:,:,left:j+1].clone()
        if head is not None:
            for key in range(j+1):
                if (key<=j-3)==(mode=='remote'):
                    for r in range(n):values[r,head,key]=v[r^1,head,key]
        outs.append((weights.unsqueeze(-1)*values).sum(2))
    h=x+block.out(t.stack(outs,1).reshape(n,l,d))
    return h+block.ff(h)


@t.no_grad()
def check(arch):
    m=make(192,arch,50111,'cpu').double()
    install_prior(m,'recent')
    m.flag=t.nn.Parameter(t.randn(192,dtype=t.double))
    p=t.nn.Linear(192,1).double()
    x=t.randn(4,13,192,dtype=t.double)
    w=t.randint(2046,(4,31))
    varied=w.clone();varied[:,14:]=(varied[:,14:]+43)%2046
    other=w.clone();other[2:]=(other[2:]+33)%2046
    flags=t.randint(2,(2046,2)).bool()
    def inputs(w):return w,masks(w[:,:-1],flags)
    baseline=forward(m,p,*inputs(w))[1]
    for layer,block in enumerate(m.body[:2]):
        for mode,h in [('suppress',None)]+[(k,j) for k in ('remote','recent') for j in range(3)]:
            t.testing.assert_close(edited(block,x,mode,h,False),direct(block,x,mode,h),rtol=0,atol=1e-12)
            def run(words):return predict(m,p,*inputs(words),layer,mode,h)
            z=run(w)
            assert not t.equal(z,baseline)
            assert t.equal(z[:,:14],run(varied)[:,:14])
            assert t.equal(z[:2],run(other)[:2])
            if mode=='remote':assert t.equal(z[:,:3],baseline[:,:3])
            if h is not None:assert t.equal(baseline,predict(m,p,*inputs(w),layer,mode,h,True))
            assert t.equal(baseline,forward(m,p,*inputs(w))[1])


if __name__=='__main__':
    t.set_num_threads(1)
    t.manual_seed(50971)
    for arch in ('dot','radial'):check(arch)
    print('Passed explicit query-by-query exchange, suppression, pair isolation, prefix causality, identical donor and exact restoration.')

from headmatch import match,signed_permutation,capture,suppress_one,insert
from distant import compare as earlier
from headmatch import compare as current
from context import recent_probe
from distant import metrics

@t.no_grad()
def matched(arch):
    m=make(192,arch,50111,'cpu').double()
    install_prior(m,'recent')
    m.flag=t.nn.Parameter(t.randn(192,dtype=t.double))
    probe=t.nn.Linear(192,1).double()
    w=t.randint(2046,(8,25))
    flags=t.randint(2,(2046,2)).bool()
    a=masks(w[:,:-1],flags)
    perm,sign=map(t.tensor,signed_permutation(192))
    own=forward(m,probe,w,a)[1]
    ref=metrics(own,w,1.3).numpy()
    fit=(m,probe,1.3,ref,recent_probe(m,probe,(w,a))[:,:,0].numpy(),'synthetic')
    v=earlier(fit,(w,a),(w,a))
    u=current(fit,(w,a),(w,a))
    t.testing.assert_close(t.tensor(u['score'][:,[0,1,2,9]]),t.tensor(v['score'][:,[0,1,2,5]]),rtol=0,atol=0)
    for layer in (0,1):
        block=m.body[layer]
        _,base=capture(m,probe,w,a,layer,'record',None)
        projs=[capture(m,probe,w,a,layer,'remote',i)[1] for i in (0,2)]
        edits,geo,diag=match([base,*projs],perm,sign)
        assert diag[2]<=0
        norms=t.stack([(p-base).norm(dim=-1) for p in projs])
        target=norms.min(0).values
        t.testing.assert_close(geo[2],target.mean(-1))
        for j,z in enumerate(edits):
            t.testing.assert_close((z-base).norm(dim=-1),target,rtol=0,atol=1e-12)
            if j>=2:t.testing.assert_close(z-base,(edits[j-2]-base)[...,perm]*sign)
        zgeo=match([base,base,projs[1]],perm,sign)
        assert all(t.equal(z,base) for z in zgeo[0])
        assert zgeo[1][5:].abs().max()==0
        # Independent suppression by explicitly dividing by retained mass.
        x=t.randn(4,24,192,dtype=t.double)
        q,k,v=block.qkv(block.norm(x)).reshape(4,24,3,3,64).permute(2,0,3,1,4).unbind(0)
        l=q@k.transpose(-1,-2)
        if arch=='radial':l-=k.square().sum(-1)[:,:,None,:]/2
        weights=(l/8+block.range_bias[:24,:24]).masked_fill(block.future[:24,:24],-t.inf).softmax(-1)
        for i in range(3):
            y=weights.clone()
            y[:,i]*=block.recent_mask[:24,:24]
            y[:,i]/=y[:,i].sum(-1,keepdim=True)
            h=x+block.out((y@v).transpose(1,2).reshape(4,24,192))
            t.testing.assert_close(suppress_one(block,x,i),h+block.ff(h),atol=1e-12,rtol=0)

if __name__=='__main__':
    for arch in ('dot','radial'):matched(arch)
    print('Passed exact raw and suppression replay, per-query calibration, zero displacement, signed permutation and single-head renormalization.')
