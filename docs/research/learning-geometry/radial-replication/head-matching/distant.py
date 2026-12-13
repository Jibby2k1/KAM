"""Frozen recipient weights, one layer per intervention, both directions per pair."""
import torch as t
import numpy as np
from train import score
from context import mass, recent_probe
from calibration import forward


def edited(block, x, mode, head, sham):
    n,l,d=x.shape
    assert n%2==0 and not block.trace and not block.measure_recent
    q,k,v=block.qkv(block.norm(x)).reshape(n,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)
    z=score(q,k,block.arm)+block.range_bias[:l,:l]
    visible=~block.future[:l,:l]
    recent=block.recent_mask[:l,:l]
    a=z.masked_fill(~visible,-t.inf).softmax(-1)
    if mode=='suppress':
        assert head is None and not sham
        y=z.masked_fill(~recent,-t.inf).softmax(-1)@v
    else:
        y=a@v
        if mode=='record':
            block.held_mass=mass(block,a).mean(-1).T
        else:
            assert mode in ('remote','recent') and head in (0,1,2)
            selected=recent if mode=='recent' else visible&~recent
            ids=t.arange(n,device=x.device)
            partner=ids if sham else ids^1
            old=v[:,head]
            delta=old.index_select(0,partner)-old
            # Equivalent to substituting V per query. Adding zero is exact in a sham.
            y[:,head]+= (a[:,head]*selected)@delta
    h=x+block.out(y.transpose(1,2).reshape(n,l,d))
    return h+block.ff(h)


def predict(m,probe,w,a,layer,mode,head=None,sham=False):
    block=m.body[layer]
    old=block.forward
    try:
        block.forward=lambda x:edited(block,x,mode,head,sham)
        return forward(m,probe,w,a)[1]
    finally:
        block.forward=old


def metrics(logits,x,beta):
    z=logits.double()
    y=x[:,1:,None]
    truth=z.gather(-1,y)
    ids=t.arange(z.size(-1),device=z.device)
    rank=1+((z>truth)|((z==truth)&(ids<y))).sum(-1)
    loss=(z*beta).logsumexp(-1)-(truth*beta).squeeze(-1)
    return t.stack([loss,rank.double().log()],0).mean(2).T


@t.no_grad()
def compare(fit,dev,panel):
    m,probe,beta,ref,masses,trace=fit
    w,a=panel
    assert len(w)%2==0 and .5<=beta<=2
    dev_mass=recent_probe(m,probe,dev)[:,:,0].cpu().numpy()
    np.testing.assert_array_equal(dev_mass,masses)
    heads=np.argsort(dev_mass,axis=-1,kind='stable')[:,[0,2]]
    scores=[];reports=[]
    checks=np.ones((2,4),dtype=bool)
    restored=np.ones((2,5),dtype=bool)
    for x,b in zip(w.split(32),a.split(32)):
        original=forward(m,probe,x,b)[1]
        baseline=metrics(original,x,beta)
        layers=[];raw=[]
        for layer in (0,1):
            assert t.equal(original,predict(m,probe,x,b,layer,'record'))
            raw.append(m.body[layer].held_mass)
            values=[baseline]
            jobs=[(mode,int(head)) for mode in ('remote','recent') for head in heads[layer]]
            for j,(mode,head) in enumerate(jobs+[('suppress',None)]):
                if head is not None:
                    checks[layer,j]&=t.equal(original,predict(m,probe,x,b,layer,mode,head,True))
                z=predict(m,probe,x,b,layer,mode,head)
                if mode=='remote':assert t.equal(z[:,:3],original[:,:3])
                values.append(metrics(z,x,beta))
                restored[layer,j]&=t.equal(original,forward(m,probe,x,b)[1])
            layers.append(t.stack(values))
        scores.append(t.stack(layers).cpu().numpy())
        reports.append(t.stack(raw).cpu().numpy())
    score=np.concatenate(scores,axis=2)
    held=np.concatenate(reports,axis=2)
    assert checks.all() and restored.all() and np.isfinite(score).all() and np.isfinite(held).all()
    for layer in (0,1):
        np.testing.assert_allclose(score[layer,0],ref,rtol=0,atol=1e-10)
    return dict(score=score,held_mass=held,dev_mass=dev_mass,heads=heads,beta=beta,
                restoration=restored,sham=checks,trace=trace,partner=np.arange(len(w))^1)


def write(task,fit,dev,panel):
    bag=compare(fit,dev,panel)
    name=f'distant-{task}.npz'
    with open(name,'xb') as f:np.savez_compressed(f,task=task,**bag)
    print(name,'complete',flush=True)
