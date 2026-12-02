"""Check the exact raw-head initialization and prespecified threshold logic."""
import torch
from run_e408 import ARMS, make_head, summarize
from head_moments_e408 import HeadMoments

p=torch.nn.Linear(3,2,bias=False,dtype=torch.float64)
x=torch.arange(6,dtype=torch.float64).view(2,3)
q=make_head(torch,p)
assert torch.equal(q(x),p(x))
opt=HeadMoments(torch,q.weight,q.bias,q.weight.clone(),.001,(.9,.999),1e-8,.01)
initial=q(x).detach().clone()
opt.coordinate_bias(torch.ones(3,dtype=torch.float64))
opt.coordinate_moments(9*torch.ones(3,dtype=torch.float64))
assert torch.equal(q(x),initial)
q(x).sum().backward()
result=opt.step(torch.tensor([.3,.8,.2],dtype=torch.float64))
assert opt.step_count==1 and result["clamped_second_moment_entries"]>=0 and torch.isfinite(q(x)).all()
rows=[{a:(.2,.3,.35) for a in ARMS}|{"moving":(.1,.1,.35)}]*5
assert all(v["passes"] for v in summarize(rows).values())
rows=[r|{"moving":(.1,.1,.40)} for r in rows]
assert not any(v["passes"] for v in summarize(rows).values())
print("E408 generated raw head, read-only offset, actual head step and three-control gates pass.")
