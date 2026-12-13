"""Within-query matching in residual coordinates immediately after the output projection."""
import numpy as np
import torch as t
from calibration import forward
from train import score
from context import recent_probe
from distant import predict,metrics


def signed_permutation(width):
    rng=np.random.Generator(np.random.PCG64(51171))
    return rng.permutation(width),2*rng.integers(2,size=width,dtype=np.int64)-1


def match(projected,perm,sign):
    own,least,most=projected
    delta=t.stack((least.double()-own.double(),most.double()-own.double()))
    lengths=delta.norm(dim=-1)
    common=lengths.amin(0)
    scale=t.where(lengths>0,common/lengths.clamp_min(t.finfo(t.float64).tiny),0.)
    true=delta*scale[...,None]
    control=true.index_select(-1,perm)*sign
    for v in (true,control):
        t.testing.assert_close(v.norm(dim=-1),common.expand_as(lengths),rtol=1e-12,atol=1e-12)
    active=common>1e-10
    cosine=t.where(active,(delta[0]*delta[1]).sum(-1)/lengths.prod(0).clamp_min(1e-20),0.)
    geo=t.stack([*lengths,common,*scale,active.double(),cosine]).mean(-1)
    proposal=own.double()+t.cat([true,control])
    edits=proposal.to(own.dtype)
    # Reverse triangle inequality bounds length error by the actual cast error.
    discrepancy=((edits.double()-own.double()).norm(dim=-1)-common).abs()
    rounding=(edits.double()-proposal).norm(dim=-1)
    tolerance=rounding+1e-12*(1.+common)
    assert t.all(discrepancy<=tolerance) and t.isfinite(discrepancy).all()
    diagnostics=t.stack([discrepancy.amax(),rounding.amax(),(discrepancy-tolerance).amax()])
    for v in edits:assert t.equal(v[:,:3],own[:,:3])
    return edits,geo,diagnostics


def suppress_one(block,x,head):
    n,l,d=x.shape
    q,k,v=block.qkv(block.norm(x)).reshape(n,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)
    z=score(q,k,block.arm)+block.range_bias[:l,:l]
    forbidden=block.future[:l,:l].expand(3,-1,-1).clone()
    forbidden[head]=~block.recent_mask[:l,:l]
    y=z.masked_fill(forbidden,-t.inf).softmax(-1)@v
    h=x+block.out(y.transpose(1,2).reshape(n,l,d))
    return h+block.ff(h)


def suppress(m,p,x,a,layer,head):
    block=m.body[layer]
    old=block.forward
    try:
        block.forward=lambda h:suppress_one(block,h,head)
        return forward(m,p,x,a)[1]
    finally:
        block.forward=old


def insert(m,p,x,a,layer,projection):
    # Each evaluation reruns the full recipient, replacing only this projected read.
    handle=m.body[layer].out.register_forward_hook(lambda mod,args,y:projection)
    try:return forward(m,p,x,a)[1]
    finally:handle.remove()


def capture(m,p,x,a,layer,mode,head,sham=False):
    values=[]
    handle=m.body[layer].out.register_forward_hook(lambda mod,args,y:values.append(y))
    try:z=predict(m,p,x,a,layer,mode,head,sham)
    finally:handle.remove()
    assert len(values)==1
    return z,values[0]


@t.no_grad()
def compare(fit,dev,panel):
    m,p,beta,ref,masses,trace=fit
    w,a=panel
    assert len(w)%2==0 and .5<=beta<=2
    dev_mass=recent_probe(m,p,dev)[:,:,0].cpu().numpy()
    np.testing.assert_array_equal(dev_mass,masses)
    heads=np.argsort(dev_mass,axis=-1,kind='stable')[:,[0,2]]
    perm,sign=signed_permutation(m.flag.numel())
    perm_t,sign_t=[t.as_tensor(v,device=w.device) for v in (perm,sign)]
    scores=[];geometry=[];casts=[]
    checks=np.ones((2,3),dtype=bool)
    restored=np.ones((2,9),dtype=bool)
    for x,b in zip(w.split(32),a.split(32)):
        def clean():return forward(m,p,x,b)[1]
        own=clean()
        layers=[];group=[]
        for layer in (0,1):
            values=[metrics(own,x,beta)]
            def record(logits):
                assert t.equal(logits[:,:3],own[:,:3])
                restored[layer,len(values)-1]&=t.equal(clean(),own)
                values.append(metrics(logits,x,beta))
            base,projection=capture(m,p,x,b,layer,'record',None)
            assert t.equal(base,own)
            checks[layer,0]&=t.equal(insert(m,p,x,b,layer,projection),own)
            projected=[projection]
            selected=list(map(int,heads[layer]))
            for j,h in enumerate(selected):
                checks[layer,j+1]&=t.equal(own,predict(m,p,x,b,layer,'remote',h,True))
                z,raw=capture(m,p,x,b,layer,'remote',h)
                assert t.equal(insert(m,p,x,b,layer,raw),z)
                projected.append(raw)
                record(z)
            edits,geo,diagnostics=match(projected,perm_t,sign_t)
            casts.append(diagnostics)
            group.append(geo)
            for edit in edits:record(insert(m,p,x,b,layer,edit))
            for h in selected:record(suppress(m,p,x,b,layer,h))
            record(predict(m,p,x,b,layer,'suppress'))
            layers.append(t.stack(values))
        scores.append(t.stack(layers).cpu().numpy())
        geometry.append(t.stack(group).cpu().numpy())
    result=np.concatenate(scores,axis=2)
    sizes=np.concatenate(geometry,axis=2)
    assert checks.all() and restored.all() and np.isfinite(result).all() and np.isfinite(sizes).all()
    for layer in (0,1):np.testing.assert_allclose(result[layer,0],ref,rtol=0,atol=1e-10)
    return dict(score=result,sizes=sizes,dev_mass=dev_mass,heads=heads,beta=beta,
                restoration=restored,sham=checks,trace=trace,partner=np.arange(len(w))^1,
                permutation=perm,sign=sign,cast_check=t.stack(casts).amax(0).cpu().numpy())


def write(task,fit,dev,panel):
    bag=compare(fit,dev,panel)
    name=f'headmatch-{task}.npz'
    with open(name,'xb') as f:np.savez_compressed(f,task=task,**bag)
    print(name,'complete',flush=True)
