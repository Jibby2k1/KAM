"""Causal source-context pooling with matched order and gradient controls."""
import torch
from torch.nn import functional as F

from joint_source import Native as Joint, rotate_source
from native_model import choose_bank, edits, loss_outputs
from native_tape import SPAN, TARGETS
from ordered_state import PREFIX, PrefixState

MODES=("mean","recent","control","detached")


class Native(Joint):
    def __init__(self,mode,seed):
        super().__init__("source",seed)
        self.regime=mode
        self.pool=PrefixState("recent" if mode=="detached" else mode)

    def derived(self,raw,values,age,depth,sham=False):
        t=torch.arange(SPAN,SPAN+TARGETS,device=raw.device)
        loc=t[None,:,None]-age.long()
        active=depth>0
        far=(age>128)&active
        available=(loc>=PREFIX)&far
        lag=torch.arange(-PREFIX,0,device=raw.device)
        positions=(loc.unsqueeze(-1)+lag).clamp(0,SPAN+TARGETS-1)
        b=torch.arange(len(raw),device=raw.device)[:,None,None,None]
        prefix=self.body.embed(raw[b,positions])
        if self.regime=="detached":
            prefix=prefix.detach()
        h=self.pool(prefix)
        if sham:
            h=rotate_source(h,available)
        v=self.body.embed(values).float()
        score=F.cosine_similarity(v,h,dim=-1,eps=1e-6)
        return score.masked_fill(~available,0),far


def fixture():
    torch.set_num_threads(2)
    torch.manual_seed(737)
    r=torch.randint(256,(2,SPAN+TARGETS))
    bank=torch.zeros(2,TARGETS,2,24,2,dtype=torch.long)
    bank[:,:,0,0]=torch.tensor([20,3])
    bank[:,:,1,0]=torch.tensor([255,2])
    bank[:,:,1,1]=torch.tensor([350,1])
    r[:,-TARGETS:]=r[:,SPAN-255:SPAN-255+TARGETS]
    models={k:Native(k,32) for k in MODES}
    first=models["mean"]
    p,v=first(r,bank)
    for m in models.values():
        assert sum(x.numel() for x in m.parameters())==sum(x.numel() for x in first.parameters())
        pp,u=m(r,bank)
        torch.testing.assert_close(p,pp,rtol=0,atol=0)
        torch.testing.assert_close(v[3],u[3],rtol=0,atol=0)
        with torch.no_grad():
            m.memory.source_weight.fill_(.7)
    a,b=models["recent"],models["detached"]
    pa,va=a(r,bank)
    pb,vb=b(r,bank)
    torch.testing.assert_close(pa,pb,rtol=0,atol=0)
    torch.testing.assert_close(va[3],vb[3],rtol=0,atol=0)
    for model,lp,read in ((a,pa,va),(b,pb,vb)):
        loss_outputs(lp,r[:,-TARGETS:],read)[0].mean().backward()
        assert torch.isfinite(model.body.embed.weight.grad).all()
    assert (a.body.embed.weight.grad-b.body.embed.weight.grad).abs().max()>0
    edited=r.clone()
    edited[:,-16:]=(edited[:,-16:]+1)%256
    p2,v2=a(edited,bank)
    torch.testing.assert_close(pa[:,:16],p2[:,:16],rtol=0,atol=0)
    torch.testing.assert_close(va[3][:,:16],v2[3][:,:16],rtol=0,atol=0)
    print("Equal parameter exposure, matched forward scores, distinct source gradients and future invariance passed.")


if __name__=="__main__":
    fixture()
