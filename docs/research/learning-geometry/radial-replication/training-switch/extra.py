import numpy as np
import torch as t
from calibration import forward
from measure import observe

@t.no_grad()
def gram(m,probe,dev):
    # Representation geometry on a fixed development probe, never test inputs.
    rows=[]
    def record(block,args,out):
        h=out[:,[19,59,99,139]].flatten(0,1).double()
        h=h-h.mean(0)
        a=h@h.T
        rows.append((a/a.norm()).cpu().numpy())
    handles=[b.register_forward_hook(record) for b in m.body[:2]]
    try:forward(m,probe,dev[0][:8],dev[1][:8])
    finally:
        for h in handles:h.remove()
    assert len(rows)==2
    return np.stack(rows)

@t.no_grad()
def fixed(m,probe,panels,beta):
    result=[]
    for u,a in panels:
        for x,mask in zip(u.split(32),a.split(32)):
            z=forward(m,probe,x,mask)[1].double()*beta
            y=x[:,1:,None]
            result.append((z.logsumexp(-1)-z.gather(-1,y).squeeze(-1)).mean(1))
    return t.cat(result).cpu().numpy()

@t.no_grad()
def extra(m,probe,dev,panels,rare,source,bag):
    beta=bag['dev2048'][0]
    for b in m.body[:2]:b.patch='clamp' if source[0]=='s' else 'open'
    bag['altdev'],bag['alt'],_=observe(m,probe,dev,panels,None,rare)
    if source=='ss':
        bag['sensitivity']=sensitivity(m,probe,panels,beta,bag['score2048'][:,1])
    for b in m.body[:2]:b.patch=None
    np.testing.assert_allclose(fixed(m,probe,panels,beta),bag['score2048'][:,1],rtol=0,atol=1e-10)

@t.no_grad()
def sensitivity(m,probe,panels,beta,reference):
    rows=[]
    for u,a in panels:
        for x,mask in zip(u.split(32),a.split(32)):
            def logits(mode):
                for block in m.body[:2]:block.patch=mode
                return forward(m,probe,x,mask)[1].double()*beta
            original=logits(None)
            altered=logits('clamp')
            delta=altered-original
            span=delta.amax(-1)-delta.amin(-1)
            p=original.log_softmax(-1)
            q=altered.log_softmax(-1)
            gap=p-q
            kl=(p.exp()*gap).sum(-1)
            reverse=-(q.exp()*gap).sum(-1)
            assert (reverse>=-1e-9).all() and (kl+reverse<=span.square()+1e-9).all()
            y=x[:,1:,None]
            signed=gap.gather(-1,y).squeeze(-1)
            assert (gap.abs().amax(-1)<=span+1e-9).all()
            assert (kl>=-1e-9).all() and (kl<=span+1e-9).all()
            centered=delta.gather(-1,y).squeeze(-1)-(p.exp()*delta).sum(-1)
            envelope=span*t.tanh(span/4)
            assert (kl+reverse<=envelope+1e-9).all()
            assert (centered-kl+signed).abs().max()<=1e-9
            cert=centered>envelope+1e-9
            assert not (cert & (signed>=0)).any()
            quadratic=span.square()/8
            assert (kl<=quadratic+1e-9).all()
            stronger=centered>t.minimum(envelope,quadratic)+1e-9
            assert not (stronger & (signed>=0)).any()
            flip=original.argmax(-1)!=altered.argmax(-1)
            rows.append(t.stack([span,signed.abs(),signed,kl,flip.double(),-p.gather(-1,y).squeeze(-1),reverse,span.square(),centered,envelope,(centered>1e-9).double(),(signed< -1e-9).double(),cert.double(),((centered>1e-9)&(signed>1e-9)).double(),stronger.double()],-1).mean(1))
    out=t.cat(rows).cpu().numpy()
    np.testing.assert_allclose(out[:,5],reference,atol=1e-10,rtol=0)
    return out
