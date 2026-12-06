"""Source and query retrieval geometry through the same trained byte embedding."""
import torch
from torch import nn
from torch.nn import functional as F

from native_model import Native as Original, choose_bank, edits, loss_outputs
from native_tape import SPAN, TARGETS

MODES = ("short", "affine", "query", "source")
HISTORY = 16


def support_vectors(raw, embed, age, active):
    t = torch.arange(SPAN, SPAN+TARGETS,device=raw.device)
    indices = t[None,:,None] - age.long()
    available = active & (indices >= HISTORY)
    lag = torch.arange(-HISTORY,0,device=raw.device)
    source_positions = (indices.unsqueeze(-1)+lag).clamp(0,SPAN+TARGETS-1)
    query_positions = t[:,None]+lag
    batch = torch.arange(len(raw),device=raw.device)[:,None,None,None]
    src = embed(raw[batch,source_positions]).float().mean(-2)
    qry = embed(raw[:,query_positions]).float().mean(-2)
    return qry.unsqueeze(2),src,available


def retune(w, far, perturbation):
    dose = (w*far).sum(-1,keepdim=True)
    logits = perturbation.masked_fill(~far, -1e9)
    z = torch.exp(logits - logits.amax(-1,keepdim=True)) * w * far
    adjusted = z * (dose/z.sum(-1,keepdim=True).clamp_min(1e-30))
    return torch.where(far,adjusted,w)


def rotate_source(x, far):
    # A cyclic within-query reassignment among valid source histories only.
    s = far.size(-1)
    ids = torch.arange(s,device=x.device)
    distance = (ids[None,:] - ids[:,None]) % s
    distance = torch.where(distance == 0,s,distance)
    allowed = torch.where(far.unsqueeze(-2),distance,2*s)
    target = allowed.argmin(-1)
    return x.gather(2,target.unsqueeze(-1).expand_as(x))


class Native(Original):
    def __init__(self, mode, seed):
        super().__init__("affine" if mode in ("query","source") else mode,seed)
        self.mode = mode
        if mode in ("query", "source"):
            self.memory.source_weight = nn.Parameter(torch.zeros(()))

    def derived(self, raw, values, age, depth, sham=False):
        active = depth>0
        q,h,valid_history = support_vectors(raw,self.body.embed,age,active)
        target = self.body.embed(values).float()
        far = (age>128)&active
        if sham:
            h=rotate_source(h,far & valid_history)
        usable = far & valid_history
        score = F.cosine_similarity(target, q if self.mode=="query" else h,dim=-1,eps=1e-6)
        return score.masked_fill(~usable,0),far

    def forward(self, raw, bank, sham=False):
        base, read = super().forward(raw,bank)
        if self.mode not in ("query","source"):
            return base,read
        v,age,d,w,alpha = read
        score,far = self.derived(raw,v,age,d,sham)
        w = retune(w,far,self.memory.source_weight*score)
        return base,(v,age,d,w,alpha)


def fixture():
    torch.set_num_threads(2)
    torch.manual_seed(4168)
    r = torch.randint(0,256,(2,SPAN+TARGETS))
    b = torch.zeros(2,TARGETS,2,24,2,dtype=torch.long)
    b[:,:,0,0] = torch.tensor([15,3])
    b[:,:,1,0] = torch.tensor([250,1])
    b[:,:,1,1] = torch.tensor([333,2])
    b[:,:,1,2] = torch.tensor([517,3])
    short,affine,query,source = [Native(k,2151) for k in MODES]
    for m in (affine,query,source):
        assert all(torch.equal(x,y) for x,y in zip(short.body.parameters(),m.body.parameters(),strict=True))
    _,ref = affine(r,b)
    for model in (query,source):
        p,u = model(r,b)
        torch.testing.assert_close(u[3], ref[3], rtol=2e-6,atol=2e-8)
        with torch.no_grad():
            model.memory.source_weight.fill_(.8)
        p,u=model(r,b)
        far = (u[1]>128)&(u[2]>0)
        torch.testing.assert_close((u[3]*far).sum(-1),(ref[3]*far).sum(-1),rtol=2e-6,atol=2e-8)
        assert torch.equal(u[3][~far],ref[3][~far])
        rr=r.clone()
        rr[:,-16:]=(rr[:,-16:]+1)%256
        p2,u2=model(rr,b)
        torch.testing.assert_close(p[:,:16],p2[:,:16],rtol=0,atol=0)
        torch.testing.assert_close(u[3][:,:16],u2[3][:,:16],rtol=0,atol=0)
        loss_outputs(p,r[:,-TARGETS:],u)[0].mean().backward()
        assert torch.isfinite(model.memory.weights.grad).all()
        assert model.memory.source_weight.grad.abs()>0
    _,relabel=source(r,b,sham=True)
    assert (relabel[3]-u[3]).abs().max()>1e-5
    print("Matched initialization, source-only gradient, fixed distant dose, causal replay and historical permutation passed.")


if __name__=="__main__":
    fixture()
