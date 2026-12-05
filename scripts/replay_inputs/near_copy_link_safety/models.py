"""Fit frozen copy-link scores and select methods on development only."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score
import torch
from torch import nn
from torch.nn import functional as F

SEEDS=(361,480,701,801,987)
LEX=(0,1,2,3)


def fit_linear(x,y):
    x1=np.column_stack((x,np.ones(len(x))))
    def fn(c):
        z=x1@c
        g=x1.T@(expit(z)-y)/len(y)+.001*c
        return float((np.logaddexp(0,z)-z*y).mean()+.0005*(c@c)),g
    r=minimize(fn,np.zeros(x1.shape[1]),jac=True,method="L-BFGS-B",
               options=dict(ftol=1e-13,gtol=1e-9,maxiter=500))
    assert r.success,r.message
    return r.x.tolist()


def net(dim):
    return nn.Sequential(nn.Linear(dim,12),nn.SiLU(),nn.Linear(12,1))


def fit_mlp(x,y,seed):
    torch.manual_seed(seed)
    model=net(x.shape[1])
    opt=torch.optim.AdamW(model.parameters(),lr=.006,weight_decay=.005)
    values=torch.tensor(x)
    labels=torch.tensor(y,dtype=torch.float32)
    order=np.random.default_rng(seed)
    for _ in range(14):
        for sample in np.array_split(order.permutation(len(x)),80):
            logits=model(values[sample]).flatten()
            loss=F.binary_cross_entropy_with_logits(logits,labels[sample])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return {name:p.detach().tolist() for name,p in model.state_dict().items()}


@torch.no_grad()
def scores(x,trained):
    p={}
    for idx in LEX:
        p[f"lex-{idx}"]=x[:,idx]
    norm=(x-np.asarray(trained["center"],dtype=np.float32))/np.asarray(trained["scale"],dtype=np.float32)
    coef=np.asarray(trained["linear"])
    p["linear"]=expit(norm@coef[:-1]+coef[-1])
    for seed in SEEDS:
        model=net(x.shape[1])
        model.load_state_dict({k:torch.tensor(v) for k,v in trained["nonlinear"][str(seed)].items()})
        p[f"silu-{seed}"]=model(torch.from_numpy(norm)).sigmoid().flatten().numpy()
    p["silu"]=np.stack([p[f"silu-{s}"] for s in SEEDS]).mean(0)
    return p


def train(x,y):
    center=x.mean(0)
    scale=x.std(0).clip(min=.01)
    xn=(x-center)/scale
    return dict(center=center.tolist(),scale=scale.tolist(),linear=fit_linear(xn,y),
                nonlinear={str(s):fit_mlp(xn,y,s) for s in SEEDS})


def cutoff(prob,y):
    order=np.argsort(-prob,kind="stable")
    p,y=prob[order],y[order]
    edge=np.flatnonzero(np.r_[p[:-1]!=p[1:], True])
    selected=np.cumsum(y)[edge]
    precision=selected/(edge+1)
    good=np.flatnonzero((precision>=.98)&(selected>=10))
    if not len(good):
        return 2.
    return float(p[edge[good[-1]]])


def indicators(prob,y,cut):
    select=prob>=cut
    tp=int((y&select).sum())
    fp=int((~y&select).sum())
    return dict(tp=tp,fp=fp,positives=int(y.sum()),size=len(y),threshold=cut,
                precision=tp/max(tp+fp,1),recall=tp/max(int(y.sum()),1),
                average_precision=float(average_precision_score(y,prob)))
