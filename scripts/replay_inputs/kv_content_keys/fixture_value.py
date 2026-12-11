"""Check one-key optimization against exhaustive evaluation in FP64."""
import torch
from value_mask import choose

g=torch.Generator().manual_seed(3711)
values=torch.randn((2,3,9,7),dtype=torch.float64,generator=g)
weights=torch.rand((2,3,4,9),dtype=torch.float64,generator=g).add(.05)
mass=torch.rand((2,3,4,1),dtype=torch.float64,generator=g).add(1.)
weighted=torch.randn((2,3,4,7),dtype=torch.float64,generator=g)
total=mass+weights.sum(-1,keepdim=True)
full=(weighted+weights@values)/total
chosen,before,after,retained=choose(weights,values,total,full,mass,weighted,"greedy",1)
updates=(weighted[...,None,:]+weights[...,None]*values[:,:,None])/(mass[...,None]+weights[...,None])
errors=(updates-full[...,None,:]).square().sum(-1)
assert torch.equal(chosen.squeeze(-1)-1,errors.argmin(-1))
assert torch.allclose(after,errors.amin(-1),rtol=0,atol=1e-13)
all_idx,_,all_err,_=choose(weights,values,total,full,mass,weighted,"greedy",9)
assert torch.equal(all_idx.sort(dim=-1).values, torch.arange(1,10).expand_as(all_idx))
assert all_err.max()<1e-25
print("Greedy one-key choices match exhaustive minimizers; all keys restore the local full read.")
