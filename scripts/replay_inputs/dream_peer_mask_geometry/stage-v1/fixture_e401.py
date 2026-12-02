"""Generated peer-geometry tests independent of the original source."""
from types import SimpleNamespace
import torch
from run_e401 import compare, generated_like

old=(dict(ordinal=0,tokens=[128000,10]),dict(ordinal=1,tokens=[11,12,13]),dict(ordinal=2,tokens=[14]))
new=(dict(ordinal=3,tokens=[128000]),old[1],dict(ordinal=4,tokens=[20,22,24,26]))
a=generated_like(old,1); b=generated_like(new,1)
assert a[1] is old[1] and b[1] is old[1]
assert [len(r["tokens"]) for r in a]==[2,3,1]
assert [len(r["tokens"]) for r in b]==[1,3,4]
assert a[0]["tokens"][:1]==b[0]["tokens"][:1]==[128000]
assert a[2]["tokens"]==b[2]["tokens"][:1]

coordinates=(torch.tensor([1]),torch.tensor([True]),torch.tensor([0]))
payload={"01-input-norm":torch.tensor([2.]),"01-attention-context":torch.tensor([4.])}
source=SimpleNamespace(exact_logits=lambda x,y: x==y)
parent=SimpleNamespace(bits=lambda _t,x,y: torch.equal(x,y),need=lambda flag,msg: flag or (_ for _ in ()).throw(ValueError(msg)))
out=(coordinates,payload,(1.,2.,3.))
moved=(coordinates,payload|{"01-attention-context":torch.tensor([4.01])},(1.,2.,3.01))
assert compare(torch,parent,source,out,out)==("exact",False)
assert compare(torch,parent,source,out,moved)==("01-attention-context",True)
print("E401 generated target byte preservation, peer length support and first suboperation controls pass.")
