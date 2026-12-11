"""Verify the unchanged candidate and conservative decision threshold."""
import torch

from credit_model import decide,design,predict

torch.manual_seed(31)
q=torch.randn(2,3,5,12)
k=torch.randn(2,3,5,5,12)
weights=torch.randn(3,12,4)
teacher=torch.randn(2,3,5,5)
scale=torch.ones(1,3,1,1)
features=design(q,k,teacher,weights,weights,scale)
assert torch.count_nonzero(features[...,0,:])==0
out=predict(features,torch.randn((3,5)))
assert torch.count_nonzero(out[...,0])==0
manual=torch.tensor([[[[0.0,.25,-.5,.1,0.],[0.,-.3,-.2,-.1,-.4]]]])
assert torch.equal(decide(manual,.25),torch.zeros_like(manual[...,0],dtype=torch.long))
assert torch.equal(decide(manual,.249),torch.tensor([[[1,0]]]))
print("Unchanged candidate is exact zero; threshold ties fall back to native rank four.")
