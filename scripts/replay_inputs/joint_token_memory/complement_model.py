"""Jointly train a bounded lexical and geometric subword decoder."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from model import DecoderBlock,VOCAB
from prepare import TARGETS,WINDOW


ARMS=("wider_lexical","dot","silu","product")
HISTORY=16
LIMIT=-math.expm1(-.15)


class MixedCache(nn.Module):
    def __init__(self,width,basis=48):
        super().__init__()
        self.key=nn.Linear(width,basis,bias=False)
        self.query=nn.Linear(width,basis,bias=False)
        self.lex_rating=nn.Linear(4,1,bias=False)
        self.geo_rating=nn.Linear(6,1,bias=False)
        self.lex_gate=nn.Linear(6,1)
        self.geo_gate=nn.Linear(8,1)
        for item in (self.lex_rating,self.geo_rating,self.lex_gate,self.geo_gate):
            nn.init.zeros_(item.weight)
        nn.init.constant_(self.lex_gate.bias,-2.2)
        nn.init.constant_(self.geo_gate.bias,-3.)

    def geometric(self,raw,embed,states,bank,arm):
        b=len(raw)
        current=torch.arange(WINDOW-TARGETS,WINDOW,device=raw.device)[None,:,None]
        positions=torch.arange(1,WINDOW-1,device=raw.device)[None,None,:]
        age=current-positions
        near=(age>0)&(age<=128)
        far=age>128
        src=embed(raw[:,:-1]).float()
        prefix=F.pad(src.cumsum(1),(0,0,1,0))
        j=positions.flatten()
        lo=(j-HISTORY).clamp_min(0)
        kinput=(prefix[:,j]-prefix[:,lo])/(j-lo).float()[:,None]
        k=self.key(kinput)
        q=self.query(states)
        dot=torch.bmm(F.normalize(q.float(),dim=-1),F.normalize(k.float(),dim=-1).transpose(1,2)).float()
        silu=torch.bmm(F.normalize(F.silu(q.float()),dim=-1),F.normalize(F.silu(k.float()),dim=-1).transpose(1,2)).float()
        sq=torch.bmm(F.normalize(q.float().square(),dim=-1),F.normalize(k.float().square(),dim=-1).transpose(1,2)).float()
        lex,d=bank.unbind(-1)
        activity=d>0
        depth=torch.zeros_like(dot)
        depth.scatter_add_(-1,(lex-1).clamp_min(0),d.float()*activity)
        # The widened control retains real lexical slots and fills from recency.
        ext=-age.float().expand_as(depth)+10000*(depth>0)+500*depth
        mx={"wider_lexical":ext,"dot":dot,"silu":silu,"product":dot+.25*sq}[arm]
        top=torch.cat((mx.masked_fill(~near,-torch.inf).topk(16,-1).indices,
                       mx.masked_fill(~far,-torch.inf).topk(8,-1).indices),-1)
        loc=top+1
        val=raw[torch.arange(b,device=raw.device)[:,None,None],loc]
        a=(current-loc).float().log2()/10
        d=depth.gather(-1,top)/8
        prior=mx.gather(-1,top)
        if arm=="wider_lexical":
            prior=.70*d*8-.35*a*10+10*dot.gather(-1,top)
        else:
            prior=10*prior
        return val,a,d,prior,loc

    def forward(self,raw,embed,states,lp,bank,arm):
        b=len(raw)
        row=torch.arange(b,device=raw.device)[:,None,None]
        current=torch.arange(WINDOW-TARGETS,WINDOW,device=raw.device)[None,:,None]
        old,depth=bank.unbind(-1)
        active=depth>0
        a=(current-old).clamp_min(1).float().log2()/10
        old_values=raw[row,old]
        nv,na,nd,prior,loc=self.geometric(raw,embed,states,bank,arm)
        lex_repeat=((old_values[...,None]==old_values[...,None,:])&active[...,None,:]).float().sum(-1)
        lex_repeat=lex_repeat/active.sum(-1,keepdim=True).clamp_min(1)
        lx=torch.stack((depth/8,a,lp.gather(-1,old_values).clamp_min(-36)/10,lex_repeat),-1)
        lscore=.70*depth-.35*a*10+self.lex_rating(lx).squeeze(-1)
        ls=lscore.masked_fill(~active,-1e10).softmax(-1)*active
        entropy=-(lp.exp()*lp).sum(-1)/6
        peak=lp.amax(-1)/8
        lsinfo=torch.stack((entropy,peak,active.float().mean(-1),(ls*depth/8).sum(-1),
                           (ls*a).sum(-1),lex_repeat.amax(-1)),-1)
        lm=LIMIT*self.lex_gate(lsinfo).squeeze(-1).float().sigmoid()*active.any(-1)
        overlaps=((nv[...,None]==old_values[...,None,:])&active[...,None,:]).any(-1)
        repeat=(nv[...,None]==nv[...,None,:]).float().mean(-1)
        ndlp=lp.gather(-1,nv).clamp_min(-36)/10
        xf=torch.stack((prior/10,na,ndlp,repeat,overlaps.float(),nd),-1)
        ns=(prior+self.geo_rating(xf).squeeze(-1)).softmax(-1)
        ginfo=torch.stack((entropy,peak,active.float().mean(-1),(ls*depth/8).sum(-1),
                           overlaps.float().mean(-1),repeat.mean(-1),
                           (prior/10).mean(-1),ndlp.mean(-1)),-1)
        gate=self.geo_gate(ginfo).squeeze(-1).float().sigmoid()
        return dict(old=old_values,valid=active,old_w=ls,old_alpha=lm,
                    new=nv,new_w=ns,gate=gate,location=loc)


class Decoder(nn.Module):
    def __init__(self,arm,seed,width=192,layers=4,heads=6,vocab=VOCAB):
        super().__init__()
        torch.manual_seed(seed)
        self.arm=arm
        self.embed=nn.Embedding(vocab,width)
        nn.init.normal_(self.embed.weight,std=.035)
        rates=10_000**(-torch.arange(0,width,2)/width)
        t=torch.arange(WINDOW)[:,None]*rates
        self.register_buffer("position",torch.stack((t.sin(),t.cos()),-1).flatten(1),persistent=False)
        self.decoder=nn.Sequential(*(DecoderBlock(width,heads) for _ in range(layers)))
        self.norm=nn.LayerNorm(width)
        self.memory=MixedCache(width)

    def forward(self,raw,bank):
        start=WINDOW-257
        seq=self.embed(raw[:,start:-1])+self.position[start:WINDOW-1]
        states=self.norm(self.decoder(seq)[:,-TARGETS:])
        lp=F.linear(states,self.embed.weight).float().log_softmax(-1)
        return lp,self.memory(raw,self.embed,states,lp,bank,self.arm)


def target_loss(lp,read,y):
    native=lp.gather(-1,y[...,None]).squeeze(-1)
    p=native.exp()
    old=(read["old"]==y[...,None])&read["valid"]
    new=read["new"]==y[...,None]
    q0=(1-read["old_alpha"])*p+read["old_alpha"]*(read["old_w"]*old).sum(-1)
    q1=(1-LIMIT)*p+LIMIT*(read["new_w"]*new).sum(-1)
    g=read["gate"]
    fit=(1-g)*q0+g*q1
    return -fit.log(),-native,-q0.log(),new.any(-1)&~old.any(-1)


def fixture():
    torch.manual_seed(91)
    torch.set_num_threads(2)
    raw=torch.randint(128,(2,WINDOW))
    bank=torch.zeros((2,TARGETS,24,2),dtype=torch.int64)
    t=torch.arange(WINDOW-TARGETS,WINDOW)
    bank[...,0,0]=t-29
    bank[...,0,1]=2
    bank[...,16,0]=t-225
    bank[...,16,1]=4
    data={}
    for name in ARMS:
        net=Decoder(name,13,width=24,layers=2,heads=3,vocab=128)
        lp,r=net(raw,bank)
        data[name]=(lp,sum(p.numel() for p in net.parameters()))
        torch.testing.assert_close(r["new_w"].sum(-1),torch.ones_like(r["gate"]),atol=4e-7,rtol=0)
        assert torch.all(r["location"]<t[None,:,None])
        future=raw.clone()
        future[:,-14:]=(future[:,-14:]+1)%128
        lp2,r2=net(future,bank)
        torch.testing.assert_close(lp[:,:-14],lp2[:,:-14],atol=0,rtol=0)
        for item in r:
            torch.testing.assert_close(r[item][:,:-14],r2[item][:,:-14],atol=0,rtol=0)
        loss,base,*_=target_loss(lp,r,raw[:,-TARGETS:])
        assert torch.all((loss-base)<=.15001)
        loss.mean().backward()
        assert torch.isfinite(net.embed.weight.grad).all()
        assert net.memory.key.weight.grad.abs().sum()>0
    for name,(lp,n) in data.items():
        assert n==data["dot"][1]
        torch.testing.assert_close(lp,data["dot"][0],atol=0,rtol=0)
    print("Equal parameters, identical start, causal support, probability floor and query/key gradients passed.")


if __name__=="__main__":
    fixture()
