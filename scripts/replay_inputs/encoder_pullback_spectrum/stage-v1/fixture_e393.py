"""Independent small-matrix checks for the span spectrum and coordinate census."""
import torch
from run_e393 import geometry, partitions, preconditioner, singular_ratio

a=torch.tensor([1.,0.,0.],dtype=torch.float64)
b=torch.tensor([0.,1.,0.],dtype=torch.float64)
assert geometry(a,b)==((1.,1.,0.),0.)
assert geometry(a,a*0)==((1.,0.,0.),None)
assert singular_ratio((a,b),(3*a,2*b))==2/3
assert singular_ratio((a,b),(3*a,-2*a))==0.
assert singular_ratio((a,a),(a,a)) is None
raw_a,raw_b=a,a+b
lift_a,lift_b=9*a,9*a+3*b
assert abs(singular_ratio((raw_a,raw_b),(lift_a,lift_b))-1/3)<=1e-14
assert abs(singular_ratio((2*raw_b,4*raw_a),(2*lift_b,4*lift_a))-1/3)<=1e-14
named=tuple((name,torch.nn.Parameter(torch.ones(size))) for name,size in (
    ("embed.weight",3),("blocks.0.norm.weight",2),("lm_head.weight",7)))
partition=partitions(torch,named,"cpu")
assert partition["head"].tolist()==list(range(5,12))
assert partition["nonhead"].tolist()==list(range(5))
assert partition["memory"].numel()==0
optimizer=torch.optim.AdamW([x for _,x in named],lr=.001,betas=(.9,.95),eps=.0001)
assert torch.all(preconditioner(torch,named,optimizer,0)==100.)
(p0,p1,p2)=(p for _,p in named)
p0.square().sum().backward()
optimizer.step()
weights=preconditioner(torch,named,optimizer,1)
assert torch.allclose(weights[:3],torch.ones(3,dtype=torch.float64)/(2.0001**.5))
assert torch.all(weights[3:]==100.)
print("E393 generated exact orthogonal, sheared, rank-one and optimizer metric checks pass.")
