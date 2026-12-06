"""Native dot decoders and matched additive and product reliability controllers."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from native_tape import SPAN, TARGETS, WIDTH

MODES = ("short", "wide", "local", "fixed", "affine", "product")


class Block(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3*width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 2*width), nn.GELU(), nn.Linear(2*width, width))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b,t,3,4,d//4).permute(2,0,3,1,4).unbind(0)
        h = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x = x + self.out(h.transpose(1,2).reshape(b,t,d))
        return x + self.mlp(self.mlp_norm(x))


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(256,64)
        nn.init.normal_(self.embed.weight,std=.06)
        rate = 10000 ** (-torch.arange(0,64,2)/64)
        z = torch.arange(512)[:,None] * rate
        self.register_buffer("positions", torch.stack((z.sin(),z.cos()),dim=-1).flatten(1), persistent=False)
        self.blocks = nn.Sequential(Block(),Block())
        self.norm = nn.LayerNorm(64)

    def forward(self, x):
        h = self.blocks(self.embed(x) + self.positions[:x.shape[1]])
        return F.linear(self.norm(h[:,-TARGETS:]), self.embed.weight).float().log_softmax(dim=-1)


def choose_bank(raw, bank, rule):
    if rule == "local":
        age, depth = bank[:,:,0].unbind(dim=-1)
    else:
        k = WIDTH - 8
        both = torch.cat((bank[:,:,0,:k], bank[:,:,1,:8]), dim=2)
        age, depth = both.unbind(dim=-1)
    index = torch.arange(SPAN,SPAN+TARGETS,device=raw.device)[None,:,None]-age
    index = index.masked_fill(depth == 0, 0)
    v = raw[:,None,:].expand(-1,TARGETS,-1).gather(2,index)
    return v,age,depth


class Memory(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.weights = nn.Parameter(torch.zeros(10)) if mode in {"affine","product"} else None

    def forward(self, logp, values, ages, depths):
        active = depths > 0
        depth = depths.float()/8
        age = torch.log2(ages.float().clamp_min(8))/11
        vote = (values.unsqueeze(-1)==values.unsqueeze(-2)) & active.unsqueeze(-2)
        multiplicity = vote.sum(-1).float()/active.sum(-1,keepdim=True).clamp_min(1)
        value_logp = logp.gather(-1, values)
        score = .70*depths.float()-.35*age*11
        if self.weights is not None:
            features = torch.stack((depth, age, multiplicity, (value_logp/8).clamp(-2,0)), dim=-1)
            score = score + (features*self.weights[:4]).sum(dim=-1)
        w = score.masked_fill(~active,-1e9).softmax(dim=-1)*active
        alpha = torch.full_like(w[:,:,0], .10)
        if self.weights is not None:
            conf = logp.amax(dim=-1).exp()
            top = multiplicity.masked_fill(~active,0).amax(dim=-1)
            mean_depth = (w*depth).sum(dim=-1)
            if self.mode == "product":
                extra = (conf*mean_depth, (1-top)*conf)
            else:
                extra = ((w*age).sum(dim=-1), (w*(ages<=128)).sum(dim=-1))
            gate = torch.stack((torch.ones_like(conf),conf,top,mean_depth,*extra),dim=-1)
            alpha = (math.log(.10/.90)+(gate*self.weights[4:]).sum(dim=-1)).sigmoid().clamp_max(.95)
        return w,alpha*active.any(dim=-1)


class Native(nn.Module):
    def __init__(self, mode, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.mode = mode
        self.body = Body()
        self.memory = Memory(mode)

    def forward(self, raw, bank):
        length = 512 if self.mode == "wide" else 128
        logp = self.body(raw[:,-length-1:-1])
        if self.mode in {"short","wide"}:
            return logp, None
        v,age,depth = choose_bank(raw,bank,self.mode)
        w,alpha = self.memory(logp,v,age,depth)
        return logp,(v,age,depth,w,alpha)


def loss_outputs(logp, labels, read=None):
    p = logp.gather(-1,labels.unsqueeze(-1)).squeeze(-1).exp()
    if read is None:
        return -p.log(), -p.log(), None
    v,age,depth,w,alpha = read
    gold = (v==labels.unsqueeze(-1)) & (depth>0)
    mass = (gold*w).sum(dim=-1)
    normal = -((1-alpha)*p+alpha*mass).log()
    return normal,-p.log(),gold


def edits(logp, labels, read):
    v,age,depth,w,alpha = read
    p = logp.gather(-1,labels.unsqueeze(-1)).squeeze(-1).exp()
    gold = (v==labels.unsqueeze(-1)) & (depth>0)
    distant = age>128
    correct_mass = (gold*distant*w).sum(dim=-1)
    wrong_mass = ((~gold)*distant*w).sum(dim=-1)
    dose = torch.minimum(correct_mass,wrong_mass)
    # Transport an equal dose using the original record scores in both edits.
    wrong = (~gold) & distant
    right = gold & distant
    first_wrong = wrong.to(torch.int64).argmax(dim=-1,keepdim=True)
    decoy = v.gather(-1,first_wrong).squeeze(-1)
    alternate = (decoy+1)%256
    alternate = (alternate+(alternate==labels))%256

    def transported(source, total, recipient, recipient_is_original=False):
        transfer = w*source*(dose/total.clamp_min(1e-20)).unsqueeze(-1)
        kept_gold = ((w-transfer)*gold).sum(dim=-1)
        if recipient_is_original:
            received_gold = (transfer*gold).sum(dim=-1)
        else:
            received_gold = transfer.sum(dim=-1)*(recipient==labels)
        return (1-alpha)*p+alpha*(kept_gold+received_gold)

    initial = (1-alpha)*p+alpha*(gold*w).sum(dim=-1)
    removal = transported(right,correct_mass,decoy)
    sham = transported(wrong,wrong_mass,alternate)
    restored = transported(right,correct_mass,decoy,recipient_is_original=True)
    return (dose,-removal.log()+initial.log(),-sham.log()+initial.log(),
            -restored.log()+initial.log(),(w*distant).sum(dim=-1),alpha)


def fixture():
    raw = torch.arange(SPAN+TARGETS).remainder(256).repeat(2,1)
    bank = torch.zeros(2,TARGETS,2,WIDTH,2,dtype=torch.long)
    bank[:,:,0,0] = torch.tensor([16,1])
    bank[:,:,1,0] = torch.tensor([256,1])
    bank[:,:,1,1] = torch.tensor([257,1])
    labels = raw[:,-TARGETS:]
    fixed = Native("fixed",8807).eval()
    out, read = fixed(raw,bank)
    for mode in MODES:
        net = Native(mode,8807).eval()
        assert all(torch.equal(a,b) for a,b in zip(net.body.parameters(),fixed.body.parameters(),strict=True))
        y,rec = net(raw,bank)
        changed = raw.clone()
        changed[:,-16:] = (changed[:,-16:]+1)%256
        a,b = net(changed,bank)
        torch.testing.assert_close(y[:,:16],a[:,:16],atol=0,rtol=0)
        if mode in {"affine","product"}:
            torch.testing.assert_close(loss_outputs(y,labels,rec)[0],loss_outputs(out,labels,read)[0],atol=0,rtol=0)
            loss_outputs(y,labels,rec)[0].mean().backward()
            assert torch.isfinite(net.memory.weights.grad).all()
    dose,cut,sham,restored,_,_ = edits(out,labels,read)
    assert (dose>0).all() and (cut>0).all()
    assert sham.abs().max()<2e-6 and restored.abs().max()<2e-6
    print("All six native arms passed shared initialization, future independence, initial read parity, gradient and edit checks")


if __name__ == "__main__":
    torch.set_num_threads(2)
    fixture()
