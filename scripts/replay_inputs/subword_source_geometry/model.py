"""Subword next-token prediction with matched causal source and query reads."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from prepare import WINDOW, TARGETS

VOCAB=50257
MODES=("short","wide","affine","query","source")
HISTORY=16


class DecoderBlock(nn.Module):
    def __init__(self,width,heads):
        super().__init__()
        self.heads=heads
        self.norm=nn.LayerNorm(width)
        self.qkv=nn.Linear(width,3*width,bias=False)
        self.out=nn.Linear(width,width,bias=False)
        self.transition=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,4*width),
                                      nn.GELU(approximate="tanh"),nn.Linear(4*width,width))

    def forward(self,x):
        b,n,d=x.shape
        q,k,v=self.qkv(self.norm(x)).view(b,n,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        h=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.out(h.transpose(1,2).reshape(b,n,d))
        return x+self.transition(x)


class CausalMemory(nn.Module):
    def __init__(self,mode,width):
        super().__init__()
        self.mode=mode
        self.weights=nn.Parameter(torch.zeros(10))
        if mode in ("query","source"):
            self.history_weight=nn.Parameter(torch.zeros(()))
            self.register_buffer("pool",torch.full((width,1,HISTORY),1/HISTORY),persistent=False)

    def forward(self,raw,bank,logp,embed):
        position,depth=bank.unbind(-1)
        step=torch.arange(WINDOW-TARGETS,WINDOW,device=raw.device)
        active=depth>0
        age=step[None,:,None]-position
        values=raw.gather(1,position.reshape(len(raw),-1)).reshape_as(position)
        value_score=logp.gather(-1,values)
        matches=(values.unsqueeze(-1)==values.unsqueeze(-2)) & active.unsqueeze(-2)
        mult=matches.sum(-1).float()/active.sum(-1,keepdim=True).clamp_min(1)
        score=.70*depth-.35*age.clamp_min(8).log2()
        coeff=self.weights
        info=torch.stack((depth/8,age.clamp_min(8).log2()/10,mult,(value_score/8).clamp(-4,0)),dim=-1)
        w=(score+(info*coeff[:4]).sum(-1)).masked_fill(~active,-1e9).softmax(-1)*active
        far=(age>128)&active
        ginfo=torch.stack((torch.ones_like(w[...,0]),logp.amax(-1).exp(),mult.masked_fill(~active,0).amax(-1),
                           (w*depth/8).sum(-1),(w*active).sum(-1),(w*far).sum(-1)),-1)
        alpha=(math.log(.1/.9)+(ginfo*coeff[4:]).sum(-1)).sigmoid()*.95*active.any(-1)
        if hasattr(self,"history_weight"):
            # Exclusive prefix at coordinate i uses [i-HISTORY, i).
            prefixes=F.conv1d(F.pad(embed(raw).transpose(1,2),(HISTORY,0)),
                              self.pool,groups=embed.embedding_dim).transpose(1,2).float()
            draw=torch.arange(len(raw),device=raw.device)[:,None,None]
            prefix=prefixes[:,step,None,:] if self.mode=="query" else prefixes[draw,position]
            valid=far&(position>=HISTORY)
            tilt=(self.history_weight*F.cosine_similarity(embed(values).float(),prefix,dim=-1,eps=1e-6)).masked_fill(~valid,0)
            logits=tilt.masked_fill(~far,-1e9)
            vote=torch.exp(logits-logits.amax(-1,keepdim=True))*w*far
            dose=(w*far).sum(-1,keepdim=True)
            vote=vote*(dose/vote.sum(-1,keepdim=True).clamp_min(1e-30))
            w=torch.where(far,vote,w)
        return values,active,w,alpha


class Model(nn.Module):
    def __init__(self,mode,seed,width=192,layers=4,heads=6,vocab=VOCAB):
        super().__init__()
        torch.manual_seed(seed)
        self.mode=mode
        self.embed=nn.Embedding(vocab,width)
        nn.init.normal_(self.embed.weight,std=.035)
        rates=10_000**(-torch.arange(0,width,2)/width)
        pos=torch.arange(WINDOW)[:,None]*rates
        self.register_buffer("position",torch.stack((pos.sin(),pos.cos()),dim=-1).flatten(1),persistent=False)
        self.decoder=nn.Sequential(*(DecoderBlock(width,heads) for _ in range(layers)))
        self.norm=nn.LayerNorm(width)
        self.memory=CausalMemory(mode,width) if mode not in ("short","wide") else None

    def forward(self,raw,bank):
        window=WINDOW-1 if self.mode=="wide" else 256
        start=WINDOW-window-1
        sequence=self.embed(raw[:,start:-1])+self.position[start:WINDOW-1]
        states=self.norm(self.decoder(sequence)[:,-TARGETS:])
        lp=F.linear(states,self.embed.weight).float().log_softmax(-1)
        read=self.memory(raw,bank,lp,self.embed) if self.memory is not None else None
        return lp,read


def loss_outputs(logp,target,read):
    base=logp.gather(-1,target.unsqueeze(-1)).squeeze(-1)
    if read is None:
        return -base,-base,None
    values,active,vote,alpha=read
    hit=(values==target.unsqueeze(-1))&active
    p=(1-alpha)*base.exp()+alpha*(hit*vote).sum(-1)
    return -p.log(),-base,hit


def fixture():
    torch.set_num_threads(2)
    torch.manual_seed(63)
    raw=torch.randint(256,(2,WINDOW))
    t=torch.arange(WINDOW-TARGETS,WINDOW)
    raw[:,-TARGETS:]=raw[:,t-245]
    bank=torch.zeros((2,TARGETS,24,2),dtype=torch.long)
    bank[:,:,0,0],bank[:,:,0,1]=t-7,3
    bank[:,:,16,0],bank[:,:,16,1]=t-245,2
    bank[:,:,17,0],bank[:,:,17,1]=t-370,3
    modes={k:Model(k,31,width=24,layers=2,heads=3,vocab=256) for k in MODES}
    affine=modes["affine"]
    p,a=affine(raw,bank)
    for m in ("source","query"):
        net=modes[m]
        lp,o=net(raw,bank)
        torch.testing.assert_close(lp,p,rtol=0,atol=0)
        torch.testing.assert_close(o[2],a[2],rtol=2e-6,atol=2e-8)
        with torch.no_grad():
            net.memory.history_weight.fill_(.75)
        lp,o=net(raw,bank)
        far=bank[...,0]<t[None,:,None]-128
        far=far&o[1]
        torch.testing.assert_close((o[2]*far).sum(-1),(a[2]*far).sum(-1),rtol=2e-6,atol=2e-8)
        assert torch.equal(o[2][~far],a[2][~far])
        x=raw.clone()
        x[:,-16:]=(x[:,-16:]+1)%256
        lp2,o2=net(x,bank)
        torch.testing.assert_close(lp[:,:-16],lp2[:,:-16],rtol=0,atol=0)
        torch.testing.assert_close(o[2][:,:-16],o2[2][:,:-16],rtol=0,atol=0)
        loss_outputs(lp,raw[:,-TARGETS:],o)[0].mean().backward()
        assert net.memory.history_weight.grad.abs()>0
    assert sum(i.numel() for i in modes["query"].parameters())==sum(i.numel() for i in modes["source"].parameters())
    print("Same initialization, causal gradient, short/distant dose and matched subword parameter counts passed.")


if __name__=="__main__":
    fixture()
