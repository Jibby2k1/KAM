"""Verify matched initialization, nonlinearity, and score factorization."""
import torch

from margin_model import Router,feature,loss

torch.manual_seed(79)
q=torch.randn(2,3,9,12,dtype=torch.float64)
k=torch.randn(2,3,7,12,dtype=torch.float64)
w=torch.randn(3,12,4,dtype=torch.float64)
linear=Router(w,w,"linear")
bent=Router(w,w,"nonlinear")
assert sum(x.numel() for x in linear.parameters())==sum(x.numel() for x in bent.parameters())
assert torch.equal(linear(q,k),bent(q,k))
even=torch.ones((1,1),dtype=torch.float64)
odd=torch.tensor([[[[1.],[-1.],[0.]]]],dtype=torch.float64)
before=feature(odd,even,"linear")
after=feature(odd,even,"nonlinear")
assert abs(float(before.sum()))<1e-15
assert abs(float(after.sum()-2*even.tanh().square()))<1e-15
with torch.no_grad():
    bent.q_gain.copy_(torch.randn_like(bent.q_gain))
    bent.k_gain.copy_(torch.randn_like(bent.k_gain))
assert (torch.linalg.matrix_rank(bent(q,k))<=4).all()
teacher=(q@k.transpose(-1,-2)).detach()
target=teacher.topk(4,dim=-1).indices
for model in (linear,bent):
    score=loss(model(q,k),teacher,target)
    score.backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())
print("Identical zero-gain scores, matched counts, nonzero curvature, rank bound, and gradients verified.")
