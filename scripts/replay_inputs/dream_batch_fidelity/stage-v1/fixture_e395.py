"""Check the blinded geometry and score classification without natural inputs."""
from types import SimpleNamespace
from run_e395 import Trace, compare, permute, hash_order
import torch

mode="letter-012"
batch=[{"ordinal":i} for i in range(8)]
assert [row["ordinal"] for row in permute(batch,0,3)] == [3,1,2,0,4,5,6,7]
assert batch[0]["ordinal"]==0
trace=Trace(SimpleNamespace(timed=lambda *args: (tuple(range(8)),1.,[])))
trace.timed((batch[4],*batch[:7]),32,mode)
assert trace.records[4,mode][2]==0
positions=(torch.arange(3),torch.ones(3,dtype=torch.bool),torch.arange(3))
a=tuple(torch.zeros(8) for _ in range(34))
b=list(a)
b[3]=torch.ones(8)
out=(positions,a,(1.,2.,3.))
source=SimpleNamespace(exact_logits=lambda x,y: x==y)
assert compare(torch,source,out,out)==("exact",False)
assert compare(torch,source,out,(positions,tuple(b),(1.,4.,3.)))==("layer-03",True)
assert compare(torch,source,out,(positions,a,(1.,4.,3.)))==("choice-head-only",True)
assert hash_order({(15,mode),(22,mode)},"generated")==hash_order([(22,mode),(15,mode)],"generated")
print("E395 generated physical slot swaps, first target layer and tie-order checks pass.")
