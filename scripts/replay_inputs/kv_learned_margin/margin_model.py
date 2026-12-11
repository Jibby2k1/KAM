"""Matched linear and input-conditioned score factorizations."""
import torch
from torch import nn


def feature(x,gain,arm):
    g=gain.tanh()[None,:,None]
    if arm=="nonlinear":
        return x*(1+g*x.tanh())
    if arm=="linear":
        return x*(1+g)
    raise ValueError(arm)


def project_pair(query,key,q_weight,k_weight,q_gain,k_gain,arm):
    q=feature(query@q_weight,q_gain,arm)
    k=feature(key@k_weight,k_gain,arm)
    return q@k.transpose(-1,-2)


class Router(nn.Module):
    def __init__(self,q,k,arm):
        super().__init__()
        self.q=nn.Parameter(q.clone())
        self.k=nn.Parameter(k.clone())
        self.q_gain=nn.Parameter(torch.zeros_like(q[:,0]))
        self.k_gain=nn.Parameter(torch.zeros_like(k[:,0]))
        self.arm=arm

    def forward(self,query,key):
        return project_pair(query,key,self.q,self.k,self.q_gain,self.k_gain,self.arm)


def loss(logits,teacher,top4):
    probability=teacher.softmax(-1)
    truth=torch.zeros_like(logits,dtype=torch.bool).scatter_(-1,top4,True)
    negative=logits.masked_fill(truth,-torch.inf).amax(-1,keepdim=True)
    cost=nn.functional.softplus(.25+negative-logits.gather(-1,top4))
    weight=probability.gather(-1,top4)
    within=weight/weight.sum(-1,keepdim=True)
    return -(probability*logits.log_softmax(-1)).sum(-1).mean()+.25*(within*cost).sum(-1).mean()
