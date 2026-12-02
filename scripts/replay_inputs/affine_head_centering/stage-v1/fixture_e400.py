"""Generated tests of forward equivalence and paired fixed-seed gate logic."""
import torch
from run_e400 import ARMS, affine, centered_offset, summarize

torch.set_default_dtype(torch.float64)
first=torch.nn.Linear(3,2,bias=False)
vals=torch.tensor([[1.,2.,3.],[2.,3.,4.]])
zero=torch.zeros(3)
mu=vals.mean(0)
model=affine(torch,first,mu)
assert torch.equal(model(vals),first(vals))
offset=centered_offset(torch,mu,1)
assert abs(float(offset.double().dot(mu))) < 1e-6*float(mu.dot(mu))
same=affine(torch,first,zero)
assert torch.equal(model(vals),same(vals))
model(vals).sum().backward()
same(vals).sum().backward()
assert torch.equal(model.weight.grad,torch.zeros_like(model.weight))
assert torch.equal(same.weight.grad,vals.sum(0).expand(2,-1))
assert torch.equal(model.bias.grad,same.bias.grad)
with torch.no_grad():
    model.weight.add_(.5); same.weight.add_(.5)
    same.bias.copy_(model.bias-torch.nn.functional.linear(mu,model.weight-model.initial_weight))
assert torch.equal(model(vals),same(vals))
rows=[{ARMS[0]:(.3,.4,.3),ARMS[1]:(.1,.1,.301),ARMS[2]:(.2,.3,.299)}]*5
assert all(v["passes"] for v in summarize(rows).values())
rows=[r|{ARMS[1]:(.1,.1,.400)} for r in rows]
assert not any(v["passes"] for v in summarize(rows).values())
print("E400 generated initial equivalence, exact centered derivatives, matched capacity and paired gates pass.")
