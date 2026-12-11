"""Change the row weights of affine conditional curvature, keeping NLL gradients intact."""
import numpy as np
import torch

from hit_common import ARMS, SHAMS
from metric import DIM, TOL, scatter


def assignments(data, age):
    # Fit labels move only in the construction of the sham metric.
    # Both bins are computed before accessing the observed support hit.
    m = data.mass.detach().cpu().numpy()
    width = data.data.width.detach().cpu().numpy()
    decile = np.minimum(9,np.floor(10*m).astype(np.int64))
    logbin = np.where(width>0,1+np.floor(np.log2(np.maximum(1,width))).astype(np.int64),0)
    assert np.all(logbin<64) and np.all(decile>=0)
    bins = 64*decile + logbin
    groups = [np.flatnonzero(bins==b) for b in np.unique(bins)]
    hit = data.data.hit.detach().cpu().numpy().astype(np.int64)
    order = np.arange(len(hit))
    donors,changed = {},{}
    for j,name in enumerate(SHAMS):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([986671,age,j])))
        donor = order.copy()
        for indices in groups:
            donor[indices] = rng.permutation(indices)
        assert np.array_equal(np.sort(donor),order) and np.array_equal(bins,bins[donor])
        assert np.array_equal(np.bincount(bins,weights=hit),np.bincount(bins,weights=hit[donor]))
        donors[name] = torch.as_tensor(hit[donor],device=data.x.device,dtype=torch.float64)
        changed[name] = int(np.sum(hit[donor]!=hit))
    return donors,changed


def weighted_covariance(data,q,weights):
    means = scatter(data.x*q[:,None],data.row,data.n)
    residual = data.x - means[data.row]
    return residual.T @ (residual * (q*weights[data.row])[:,None]) / data.n


class Heads:
    def __init__(self,device):
        self.theta = {k:torch.zeros(DIM,device=device,dtype=torch.float64) for k in ARMS}
        self.m = {k:torch.zeros_like(t) for k,t in self.theta.items()}
        self.age = 0

    @torch.no_grad()
    def step(self,data,reference_kl):
        self.age += 1
        donors,changed = assignments(data,self.age)
        record = {}
        hit = data.data.hit.double()
        for k,t in self.theta.items():
            target = t.new_tensor(reference_kl)
            q = data.conditional(t)
            grad, f = data.geometry(q)
            self.m[k].mul_(.9).add_(grad,alpha=.1)
            first = self.m[k]/(1-.9**self.age)
            if k in ('full','diagonal'):
                mat = f
            else:
                weights = donors[k] if k in donors else hit
                mat = weighted_covariance(data,q,weights)
            if k in ('diagonal','observed_diagonal'):
                mat = mat.diag().diag()
            # All arms retain the predictive trace rule, regardless of row weights.
            damp = .01*f.diag().mean()+1e-8
            delta = torch.linalg.solve(mat+damp*torch.eye(DIM,device=t.device,dtype=t.dtype),-first)
            update = data.match(q,delta,f,target)
            nxt = t + update
            actual = data.movement(q,nxt-t)(1.)
            assert torch.isfinite(actual) and actual>0 and (actual/target-1).abs()<=TOL
            self.theta[k] = nxt
            record[k] = float(actual)
        return {'kl':record,'changed':changed,'targets':data.n,'hits':int(hit.sum())}
