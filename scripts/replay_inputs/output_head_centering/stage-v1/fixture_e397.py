"""Generated common-mode identity and paired gate verification."""
import torch
from run_e397 import boot, choose, split_joint

torch.set_default_dtype(torch.float64)
h=torch.tensor([[1.,2.,4.],[3.,4.,6.],[5.,6.,8.]])
x=torch.tensor([[1.,-1.],[3.,4.],[5.,-3.]])
d,m,c=split_joint(torch,h,(x,))
assert torch.equal(d[0],m[0]+c[0])
assert torch.equal(m[0][0],sum(x[:,0])*h.mean(0))
assert torch.equal(c[0],x.T@(h-h.mean(0)))
a=torch.tensor([[1.,0.],[0.,0.]])
b=torch.tensor([[0.,1.],[0.,0.]])
flag,arms=choose(torch,a,b,123)
assert flag=="qualified" and torch.equal(arms[0],b)
assert abs(float(arms[1].norm()-a.norm()))<=1e-12
assert abs(float((arms[1]-a).norm()-(b-a).norm()))<=1e-12
assert abs(float(arms[1].flatten().dot(b.flatten())))<=1e-12
assert choose(torch,a,10*b,123)[0]=="scale-cap"
assert choose(torch,a,a,123)[0]=="small-edit"
valid={"stock":(-1.,1.,0.),"centered":(-1.,-1.,0.),"sham":(1.,1.,0.)}
assert boot({x:[valid]*3 for x in range(5)})["passes_mechanism"]
assert not boot({x:[valid] for x in range(5)})["passes_eligibility"]
adverse=valid|{"centered":(-1.,-1.,.01)}
assert not boot({x:[adverse]*3 for x in range(5)})["passes_mechanism"]
print("E397 generated decomposition, sham norm/chord and independent held-decision cases pass.")
