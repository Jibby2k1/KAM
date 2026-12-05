"""Equal-candidate scorers optimized through Bayesian trust and safety smoothing."""
import numpy as np
from scipy.optimize import minimize, minimize_scalar

ALPHA = .04
RETAIN = .86
INITIAL = 2 / 7
CACHE_MIX = .75
RIDGE = .0001
PAIRS = ((0,1),(0,2),(1,2),(2,3))


def maps(x, arm):
    if arm=="separable":
        extra=x*x
    elif arm=="interaction":
        extra=np.stack([x[...,i]*x[...,j] for i,j in PAIRS],axis=-1)
    else:
        raise ValueError(f"unknown score map {arm}")
    return np.concatenate((x,extra),axis=-1)


def weights(scores, present):
    masked=np.where(present,scores,-1e4)
    e=np.exp(masked-masked.max(axis=-1,keepdims=True))*present
    return e/np.maximum(e.sum(axis=-1,keepdims=True),1)


def likelihood(base,cache,available,marginal,epsilon,derivative=False):
    """Differentiate ordinary prediction, carrying evidence from earlier bytes."""
    heavy=np.where(available,(1-CACHE_MIX)*base+CACHE_MIX*cache,base)
    p=np.empty_like(base)
    raw=np.empty_like(base)
    p[:,0]=INITIAL
    for j in range(base.shape[1]):
        w=p[:,j]
        raw[:,j]=(1-w)*base[:,j]+w*heavy[:,j]
        if j+1<base.shape[1]:
            p[:,j+1]=ALPHA+RETAIN*w*heavy[:,j]/raw[:,j]
    final=(1-epsilon)*raw+epsilon*marginal
    loss=-np.log(final)
    if not derivative:
        return loss,p
    dloss=-(1-epsilon)/final
    dstate=dloss*(heavy-base)
    dheavy=dloss*p
    carry=dstate[:,-1].copy()
    for j in range(base.shape[1]-2,-1,-1):
        common=carry*RETAIN*base[:,j]/raw[:,j]**2
        dheavy[:,j]+=common*p[:,j]*(1-p[:,j])
        carry=dstate[:,j]+common*heavy[:,j]
    return loss, dheavy*CACHE_MIX*available


def score(w, features, offset, present, correct, base, marginal, epsilon, gradient=False):
    avail=present.any(axis=-1)
    W=weights(offset + features@w,present)
    c=(W*correct).sum(axis=-1)
    if gradient:
        loss,d=likelihood(base,c,avail,marginal,epsilon,True)
        slope=W*(correct-c[...,None])*d[...,None]
        return float(loss.mean()), features.reshape(-1,len(w)).T@slope.ravel()/base.size
    loss,p=likelihood(base,c,avail,marginal,epsilon)
    return loss,p,c,W


def smoothing(base, cache, avail, marginal):
    def loss(e):
        L,_=likelihood(base,cache,avail,marginal,e)
        return float(L.mean())
    fit=minimize_scalar(loss,bounds=(0,.08),method="bounded",options={"xatol":1e-12})
    if not fit.success:
        raise ValueError("safety mixture fit did not converge")
    return min((0.,float(fit.x),.08),key=loss)


def fit(features, fixed, present, correct, base, marginal, epsilon):
    def obj(w):
        l,g=score(w,features,fixed,present,correct,base,marginal,epsilon,True)
        return l+RIDGE*(w@w), g+2*RIDGE*w
    starts=.12*np.sin(1+np.arange(features.shape[-1]))
    all_runs=[]
    for initial in (np.zeros_like(starts),starts,-starts):
        trace=[obj(initial)[0]]
        def add(w):
            trace.append(obj(w)[0])
        opt=minimize(obj,initial,jac=True,method="L-BFGS-B",bounds=[(-8,8)]*len(starts),
                     callback=add,options={"gtol":2e-7,"ftol":1e-13,"maxiter":150})
        grad=opt.jac
        projected=np.where(((opt.x<=-8+1e-10)&(grad>0))|((opt.x>=8-1e-10)&(grad<0)),0.,grad)
        residual=float(np.linalg.norm(projected,np.inf))
        if not opt.success or residual>5e-6:
            raise ValueError(f"memory scoring failed to converge: {opt.message}, {residual}")
        all_runs.append({"weights":opt.x.tolist(),"objective":float(opt.fun),"trace":trace,"projected_gradient":residual})
    best=min(range(len(all_runs)),key=lambda k:all_runs[k]["objective"])
    return {"attempts":all_runs,"selected":best,"weights":all_runs[best]["weights"]}


def audit():
    import torch
    rng=np.random.default_rng(81824)
    x=rng.uniform(0,1,(4,13,5,4))
    present=rng.random(x.shape[:-1])>.25
    present[:,2]=False
    correct=(rng.random(x.shape[:-1])>.6)&present
    offset=rng.normal(size=present.shape)
    adjusted=weights(offset+rng.normal(size=present.shape[:-1])[...,None],present)
    np.testing.assert_allclose(weights(offset,present),adjusted,atol=2e-15,rtol=0)
    np.testing.assert_allclose(weights(offset,present).sum(axis=-1),present.any(axis=-1),atol=2e-15,rtol=0)
    base=np.exp(rng.uniform(-9,0,present.shape[:2]))
    marginal=np.exp(rng.uniform(-8,-2,present.shape[:2]))
    eps=.013
    errors={}
    for arm in ("separable","interaction"):
        features=maps(x,arm)
        w=rng.normal(size=8)
        probe=torch.tensor(w,requires_grad=True)
        a,o,mask,out,b,u=map(torch.tensor,(features,offset,present,correct,base,marginal))
        logits=torch.where(mask,o+a@probe,-1e4)
        probs=torch.softmax(logits,dim=-1)*mask
        cache=(probs*out).sum(dim=-1)
        heavy=torch.where(mask.any(dim=-1),.25*b+.75*cache,b)
        p=torch.full_like(b[:,0], INITIAL)
        losses=[]
        for t in range(b.shape[1]):
            pred=torch.lerp(b[:,t],heavy[:,t],p)
            losses.append(-torch.lerp(pred,u[:,t],eps).log())
            p=.04+.86*p*heavy[:,t]/pred
        loss=torch.stack(losses).mean()
        loss.backward()
        scalar,grad=score(w,features,offset,present,correct,base,marginal,eps,True)
        errors[arm]=max(abs(scalar-loss.item()),float(np.max(np.abs(grad-probe.grad.numpy()))))
    if max(errors.values())>1e-11:
        raise ValueError(f"memory scorer gradient differs from autodiff: {errors}")
    return errors
