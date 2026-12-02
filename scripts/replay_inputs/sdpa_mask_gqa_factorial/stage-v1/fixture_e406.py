"""Ensure the generated probe changes peer visibility without changing its target."""
import torch
from run_e406 import full_inputs, tensor_bits

q,k,v,(kr,vr),mask=full_inputs(16,device="cpu")
assert q.shape==(8,32,16,128) and k.shape==(8,8,16,128)
assert all(tensor_bits(kr[:,j*4+d],k[:,j]) and tensor_bits(vr[:,j*4+d],v[:,j])
           for j in range(8) for d in range(4))
assert torch.equal(mask[0,0].eq(0),torch.ones(16,16,dtype=torch.bool).tril())
assert not torch.equal(mask[-1],mask[0])
assert mask[-1,0,:3].eq(0).all()
print("E406 generated causal target and repeated-key-value geometry are exact.")
