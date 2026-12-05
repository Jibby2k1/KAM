"""Matched shared contextual projections in a normalized outer-context reader."""
import numpy as np
from scipy.optimize import minimize
import torch
from torch import nn
from torch.nn import functional as F

from read_model import likelihood, weights

ARMS=("identity","square","silu")


class ContextRead(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm=arm
        self.projection=nn.Linear(64,16,bias=False)
        self.gain=nn.Parameter(torch.zeros(()))

    def encode(self, raw):
        v=self.projection(raw.to(dtype=self.projection.weight.dtype)/4)
        if self.arm=="square":
            v=v*v.abs()
        elif self.arm=="silu":
            v=F.silu(v)
        return F.normalize(v,dim=-1,eps=1e-6)

    def forward(self, query, key):
        q=self.encode(query)
        k=self.encode(key)
        return 4*self.gain.tanh()*(q[...,None,:]*k).sum(dim=-1)


def score_weights(logits,present):
    masked=torch.where(present,logits,-torch.inf)
    masked=torch.where(present.any(dim=-1,keepdim=True),masked,0.)
    return masked.softmax(dim=-1)*present


def fit_long(covariate, scores, present, correct, b, u, epsilon):
    allow=present.any(axis=-1)
    def objective(w):
        mass=weights(scores+covariate@w,present)
        cache=(mass*correct).sum(axis=-1)
        loss,d=likelihood(b,cache,allow,u,epsilon,True)
        grad_mass=mass*(correct-cache[...,None])*d[...,None]
        slope=covariate.reshape(-1,2).T@grad_mass.ravel()/b.size
        return loss.mean()+.0001*(w@w),slope+.0002*w
    optimum=minimize(objective,np.zeros(2),jac=True,method="L-BFGS-B",bounds=[(0,8)]*2,
                     options={"gtol":1e-8,"ftol":1e-13,"maxiter":100})
    grad=np.where(((optimum.x<1e-10)&(optimum.jac>0))|((optimum.x>8-1e-10)&(optimum.jac<0)),0.,optimum.jac)
    if not optimum.success or np.linalg.norm(grad,np.inf)>1e-6:
        raise ValueError("long lexical control did not converge")
    return optimum.x


def audit_gradient():
    """Verify that the NumPy posterior adjoint yields the same torch parameter gradient."""
    rng=np.random.default_rng(5577)
    q=rng.integers(-3,4,(2,11,64),dtype=np.int8)
    k=rng.integers(-3,4,(2,11,4,64),dtype=np.int8)
    present=rng.random(k.shape[:-1])>.2
    present[:,2]=False
    hit=rng.random(k.shape[:-1])>.6
    off=rng.normal(size=hit.shape)
    b,u=np.exp(rng.uniform(-8,0,(2,2,11)))
    data=tuple(map(torch.as_tensor,(q,k,present,hit,off)))
    errors={}
    for arm in ARMS:
        torch.manual_seed(1716)
        model=ContextRead(arm).double()
        with torch.no_grad():
            model.gain.fill_(.34)
        Q,K,P,Y,O=data
        probability=(score_weights(O+model(Q,K),P)*Y).sum(dim=-1)
        _,slope=likelihood(b,probability.detach().numpy(),present.any(axis=-1),u,.008,True)
        observed=torch.autograd.grad(probability,tuple(model.parameters()),torch.from_numpy(slope/probability.numel()),retain_graph=True)
        cache=torch.where(P.any(dim=-1),.25*torch.from_numpy(b)+.75*probability,torch.from_numpy(b))
        trust=torch.full_like(cache[:,0],2/7)
        losses=[]
        for i in range(cache.shape[1]):
            local=torch.from_numpy(b[:,i])
            prob=(1-trust)*local+trust*cache[:,i]
            losses.append(-(.992*prob+.008*torch.from_numpy(u[:,i])).log())
            trust=.04+.86*trust*cache[:,i]/prob
        expected=torch.autograd.grad(torch.stack(losses).mean(),tuple(model.parameters()))
        errors[arm]=max((x-y).abs().max().item() for x,y in zip(observed,expected))
        if errors[arm]>1e-11:
            raise ValueError("whole reader gradient mismatch")
    return errors
