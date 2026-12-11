"""Vary only the coordinate frame used for predictive-curvature approximation."""
import json
from pathlib import Path
import torch
from metric import DIM, TOL

ROTATIONS = tuple(f'diag_r{i}' for i in range(1,9))
ARMS = ('full','diagonal','full_r1','diag_signed',*ROTATIONS)
EQUIVARIANT = {'full_r1':'full','diag_signed':'diagonal'}


def transforms(device):
    raw = json.loads(Path(__file__).with_name('BASES.json').read_text())
    stack = torch.tensor(raw['rotations']+[raw['signed']],dtype=torch.float64)
    eye = torch.eye(DIM,dtype=torch.float64)
    assert stack.shape == (9,DIM,DIM)
    for u in stack:
        torch.testing.assert_close(u.T @ u,eye,rtol=0,atol=2e-14)
    assert (torch.linalg.det(stack[:-1])>0).all()
    assert (torch.pdist(stack[:-1].flatten(1))>.1).all()
    assert set(stack[-1].flatten().tolist()) == {-1.,0.,1.}
    stack = stack.to(device)
    maps = {k:u for k,u in zip(ROTATIONS,stack[:-1])}
    maps.update(full=None,diagonal=None,full_r1=stack[0],diag_signed=stack[-1])
    return maps


def solve(f, first, full, basis=None):
    # Both the first moment and solution can be stored in the original frame.
    # The ridge is isotropic, using the same scalar trace rule in every basis.
    eye = torch.eye(DIM,device=f.device,dtype=f.dtype)
    damp = .01 * f.diag().mean() + 1e-8
    curvature = f if basis is None else basis.T @ f @ basis
    rhs = first if basis is None else basis.T @ first
    mat = curvature if full else curvature.diag().diag()
    step = torch.linalg.solve(mat + damp*eye,-rhs)
    return step if basis is None else basis @ step


class Heads:
    def __init__(self,device):
        self.bases = transforms(device)
        self.theta = {k:torch.zeros(DIM,device=device,dtype=torch.float64) for k in ARMS}
        self.m = {k:torch.zeros_like(t) for k,t in self.theta.items()}
        self.age = 0
        self.direction_error = {k:0. for k in EQUIVARIANT}

    @torch.no_grad()
    def step(self, data, reference_kl):
        self.age += 1
        record = {}
        for k,t in self.theta.items():
            target = t.new_tensor(reference_kl)
            q = data.conditional(t)
            grad, f = data.geometry(q)
            self.m[k].mul_(.9).add_(grad,alpha=.1)
            first = self.m[k] / (1 - .9 ** self.age)
            full = k in ('full','full_r1')
            direction = solve(f,first,full,self.bases[k])
            if k in EQUIVARIANT:
                direct = solve(f,first,full)
                error = float((direction-direct).norm()/direct.norm().clamp_min(1e-30))
                assert error < 1e-10, (k,error)
                self.direction_error[k] = max(self.direction_error[k],error)
            update = data.match(q,direction,f,target)
            nxt = t + update
            actual = data.movement(q,nxt-t)(1.)
            assert torch.isfinite(actual) and actual > 0
            assert (actual/target-1).abs() <= TOL, (k,actual,target)
            self.theta[k] = nxt
            record[k] = float(actual)
        return record
