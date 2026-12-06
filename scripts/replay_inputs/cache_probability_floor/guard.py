"""Sparse all-vocabulary floor evaluation for grouped cache proposals."""
import numpy as np

from held import rank
from signed import event_prob
EPS=np.finfo(float).tiny


def verify_vote(data,w,coef,strength):
    if strength==0:
        return w
    mask=data["far"]
    score=data["verify"][:,:,:len(coef)]@coef
    dose=(w*mask).sum(1,keepdims=True)
    z=np.where(mask,strength*score,-1e9)
    changed=np.exp(z-z.max(1,keepdims=True))*w*mask
    changed*=dose/np.maximum(changed.sum(1,keepdims=True),1e-30)
    answer=np.where(mask,changed,w)
    np.testing.assert_allclose((answer*mask).sum(1),dose[:,0],rtol=0,atol=1e-12)
    return answer


def prepare(data,old,freer):
    votes,conditional=rank(data,old)
    _,g=rank(data,freer)
    support=data["support"]
    q=support+g*(1-support)
    return votes,conditional,q


def proposal(data,w,conditional,q):
    p=data["p"]
    hit=data["gold"].any(1)
    count=data["support"]
    ordinary=np.where(hit,p/np.maximum(count,EPS),p/np.maximum(1-count,EPS))
    conditional_value=(w*data["gold"]).sum(1)
    changed=np.where(hit,(1-conditional)*ordinary+conditional*conditional_value,ordinary)
    return event_prob(q,hit)*changed


def group_vote(data,w):
    equal=(data["values"][:,:,None]==data["values"][:,None,:])&data["valid"][:,None,:]
    return (equal*w[:,None,:]).sum(2)


def repair(data,w,conditional,q,budget):
    rho=np.exp(-budget)
    P=data["support"]
    pp=proposal(data,w,conditional,q)
    cp=group_vote(data,w)
    Q=q[:,None]*((1-conditional[:,None])*data["emitted"]/np.maximum(P[:,None],EPS)
                  +conditional[:,None]*cp)
    floor=rho*data["emitted"]
    surplus=np.maximum(Q-floor,0)*data["first"]
    out_surplus=np.maximum(1-q-rho*(1-P),0)
    spare=surplus.sum(1)+out_surplus
    assert (spare>=1-rho-1e-12).all()
    f=(1-rho)/spare
    target=rho*data["p"]+f*np.maximum(pp-rho*data["p"],0)
    control=rho*data["p"]+(1-rho)*pp
    # Decompose the full vocabulary into unique emitted coordinates and one
    # complement whose adjustment multiplies every baseline byte equally.
    guarded=f[:,None]*surplus+floor*data["first"]
    outside=rho*(1-P)+f*out_surplus
    np.testing.assert_allclose(guarded.sum(1)+outside,1,rtol=0,atol=2e-12)
    observed_at_hit=np.sum(guarded*(data["gold"]&data["first"]),1)
    other=(outside/np.maximum(1-P,EPS))*data["p"]
    np.testing.assert_allclose(np.where(data["gold"].any(1),observed_at_hit,other),target,
                               atol=2e-12,rtol=1e-10)
    in_ratio=np.where(data["first"],guarded/np.maximum(data["emitted"],EPS),np.inf).min(1)
    out_ratio=outside/np.maximum(1-P,EPS)
    minimum=np.minimum(in_ratio,out_ratio)
    assert (minimum>=rho-1e-10).all()
    touched=(np.maximum(floor-Q,0)*data["first"]).sum(1)+np.maximum(rho*(1-P)-(1-q),0)
    np.testing.assert_allclose(touched,spare-(1-rho),rtol=0,atol=2e-12)
    return dict(raw=pp,repair=target,uniform=control,minimum=minimum,
                adjusted=(touched>1e-12),total_variation=touched,log_loss_budget=budget)
