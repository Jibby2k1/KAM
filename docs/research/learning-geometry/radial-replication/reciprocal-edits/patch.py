"""Paired, frozen CC and CS comparison on the same causal prefixes."""
import numpy as np
import torch as t
from base import gate, last
from calibration import forward
from align import interventions, fit


def suffix(m, probe, h, flags):
    # Preserve the recipient's own flag vector and the entire downstream reader.
    return last(m, gate(m, h, probe(h).squeeze(-1), flags, flags, 'L'))


def metrics(logits, targets, beta):
    z = logits.double()
    y = targets.unsqueeze(-1)
    truth = z.gather(-1, y)
    ids = t.arange(z.size(-1), device=z.device)
    rank = 1 + ((z > truth) | ((z == truth) & (ids < y))).sum(-1)
    q = z * beta
    nll = q.logsumexp(-1) - q.gather(-1, y).squeeze(-1)
    return t.stack([nll, rank.double().log()], 0).mean(2).T


STEPS=(0.,1.,.5,-1.)


def conjugate(q):
    d=q.size(0)
    rng=np.random.Generator(np.random.PCG64(51071))
    perm=rng.permutation(d)
    sign=2*rng.integers(2,size=d,dtype=np.int64)-1
    p=t.as_tensor(perm,device=q.device)
    s=t.as_tensor(sign,device=q.device)
    control=q.index_select(0,p).index_select(1,p)*s[:,None]*s[None,:]
    t.testing.assert_close((q-t.eye(d,device=q.device)).norm(),
                           (control-t.eye(d,device=q.device)).norm(),atol=1e-11,rtol=0)
    return control,perm,sign


def nll(m,probe,h,flags,beta,targets):
    z=suffix(m,probe,h,flags).double()*beta
    return z.logsumexp(-1)-z.gather(-1,targets[...,None]).squeeze(-1)


@t.no_grad()
def evaluate(m,probe,donor,endpoint,flags,beta,targets,verify=False):
    delta=endpoint.double()-donor.double()
    direction=delta.to(donor.dtype)
    def loss(h):return nll(m,probe,h,flags,beta,targets)
    values=[]
    for step in STEPS:
        # Use the exact stored endpoint. Subtracting and re-adding can round twice.
        h=endpoint if step==1. else (donor.double()+step*delta).to(donor.dtype)
        if step==0.:assert t.equal(h,donor)
        values.append(loss(h))
    ad=t.autograd.forward_ad
    with ad.dual_level():
        dual=ad.make_dual(donor,direction)
        primal,tangent=ad.unpack_dual(loss(dual))
        assert tangent is not None
        t.testing.assert_close(primal,values[0],rtol=0,atol=1e-10)
    # Cross-check a complete batch once per pair, recipient and direction.
    mismatch=None
    if verify:
        with t.enable_grad():
            v=donor.detach().requires_grad_(True)
            grad=t.autograd.grad(loss(v).sum(),v)[0]
        dot=(grad.double()*direction.double()).sum((1,2))/targets.size(1)
        mismatch=(dot-tangent.mean(1)).abs().max()
        assert mismatch<1e-6
    assert t.isfinite(tangent).all()
    loss_curve=t.stack(values).mean(-1)
    return loss_curve,tangent.mean(-1),delta.square().mean((1,2)),mismatch


@t.no_grad()
def compare(pair, dev, panel):
    w,flags=panel
    assert len(pair)==2 and w.shape==(len(flags),flags.size(1)+1)
    assert pair[0][3][0]==pair[1][3][0]
    for i,(m,probe,beta,trace,ref) in enumerate(pair):
        assert .5<=beta<=2.
        assert [bool(b.clamp_choice) for b in m.body[:2]]==[True,i==0]
        for b in m.body[:2]:
            assert b.patch is None and not b.capture
            b.patch='clamp'
    curves=[]; slopes=[]; displacement=[]; controls=[]
    restored=np.ones(2,dtype=bool)
    errors=np.empty((2,2))
    try:
        fitted,diag=fit(pair,dev)
        q=fitted[0]
        random,permutation,sign=conjugate(q)
        rotations=(q,random)
        for batch,(x,a) in enumerate(zip(w.split(32),flags.split(32))):
            cached=[forward(m,probe,x,a) for m,probe,*_ in pair]
            readings=[];derivatives=[];distances=[];refs=[]
            for i,(m,probe,beta,*_) in enumerate(pair):
                own,original=cached[i]
                donor=cached[1-i][0]
                states=interventions(own,donor,i,rotations)
                ref=t.stack([metrics(suffix(m,probe,h,a),x[:,1:],beta) for h in states[:3]])
                refs.append(ref)
                for j,endpoint in enumerate(states[2:]):
                    loss,slope,mse,err=evaluate(m,probe,donor,endpoint,a,beta,x[:,1:],batch==0)
                    if batch==0:errors[i,j]=err.item()
                    t.testing.assert_close(loss[0],ref[1,:,0],atol=1e-10,rtol=0)
                    if j==0:t.testing.assert_close(loss[1],ref[2,:,0],atol=1e-10,rtol=0)
                    readings.append(loss);derivatives.append(slope);distances.append(mse)
                    restored[i]&=t.equal(suffix(m,probe,own,a),original)
            curves.append(t.stack(readings).cpu().numpy())
            slopes.append(t.stack(derivatives).cpu().numpy())
            displacement.append(t.stack(distances).cpu().numpy())
            controls.append(t.stack(refs).cpu().numpy())
    finally:
        for m,*_ in pair:
            for b in m.body[:2]:b.patch=None
    score=np.concatenate(controls,axis=2)
    assert restored.all()
    for i,(*_,ref) in enumerate(pair):
        np.testing.assert_allclose(score[i,0],ref,atol=1e-10,rtol=0)
    return dict(score=score,loss=np.concatenate(curves,axis=-1).reshape(2,2,4,len(w)),
                derivative=np.concatenate(slopes,axis=-1).reshape(2,2,len(w)),
                displacement=np.concatenate(displacement,axis=-1).reshape(2,2,len(w)),
                beta=np.array([p[2] for p in pair]),trace=np.stack([p[3] for p in pair]),
                restored=restored,steps=np.array(STEPS),reverse_error=errors,
                sign=sign,permutation=permutation,rotation=q.cpu().numpy(),control=random.cpu().numpy())


def write_patch(task,pair,dev,panel):
    bag=compare(pair,dev,panel)
    name=f'reciprocal-{task}.npz'
    with open(name,'xb') as f:np.savez_compressed(f,task=task,**bag)
    print(name,'complete',flush=True)
