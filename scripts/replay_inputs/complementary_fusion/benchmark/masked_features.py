"""Store strictly causal candidate features and immutable lexical baseline votes."""
import hashlib

import numpy as np
import torch
from torch.nn import functional as F

from capture import BATCH,LOCAL,logits
from prepare import TARGETS,WINDOW,sha_file
from readout import BOUND,SEEDS,read,start,weights


ARMS=("dot","silu","product","recency","wider_lexical")


def select(scores,near,far):
    x=scores.masked_fill(~near,-torch.inf).topk(16,dim=-1).indices
    y=scores.masked_fill(~far,-torch.inf).topk(8,dim=-1).indices
    return torch.cat((x,y),-1)


def archived_copy(prior,previous,learned):
    sealed=read(previous/"SEALED.json")
    with np.load(learned/"basis.npz",allow_pickle=False) as f:
        b=f["random"]
    assert hashlib.sha256(b.tobytes()).hexdigest()==read(previous/"features"/"train.json")["basis"]
    fit={}
    for seed in SEEDS:
        path=previous/"fits"/f"{seed}.json"
        assert sha_file(path)==sealed["fits"][str(seed)]
        u=read(path)["arms"]["adaptive"]["state"]
        fit[seed]=dict(scale=u["scale"],weight=torch.as_tensor(u["gate.weight"][0],device="cuda"),
                       bias=u["gate.bias"][0])
    return torch.as_tensor(b,device="cuda"),fit


def fields(model,dec,embed,basis,copy,tokens,addresses,left,keep):
    raw=torch.as_tensor(tokens.astype(np.int64),device="cuda")
    lex,depth=torch.as_tensor(addresses.astype(np.int64),device="cuda").unbind(-1)
    valid=depth>0
    current=torch.arange(WINDOW-TARGETS,WINDOW,device=raw.device)[None,:,None]
    batch=torch.arange(len(raw),device=raw.device)[:,None,None]
    pos=torch.arange(1,WINDOW-1,device=raw.device)[None,None,:]
    age=current-pos
    real=pos>left[:,None,None]
    near=(age>0)&(age<=128)&real
    far=(age>128)&real
    assert torch.all(~valid|((lex>0)&(lex<current)))
    short=logits(model,raw[:,-LOCAL-1:-1],WINDOW-LOCAL-1)[:,-TARGETS:].float()
    whole=logits(model,raw[:,:-1],0).float()
    keys=whole[:,:-1]
    lp=F.linear(short,dec).log_softmax(-1)
    full_lp=F.linear(whole[:,-TARGETS:],dec).log_softmax(-1)
    p=lp.exp()
    lex_token=raw[batch,lex]
    lex_age=(current-lex).clamp_min(1).float().log2()/10
    g=start(dict(depth=depth.cpu().numpy(),age=(current-lex).cpu().numpy()))
    va=valid.cpu().numpy().reshape(-1,valid.shape[-1])
    rating=weights(dict(valid=va),g.reshape(va.shape)).reshape(valid.shape)
    w=torch.as_tensor(rating,dtype=torch.float32,device="cuda")
    pool=(embed[lex_token]*w[...,None]).sum(-2)
    q=short@basis
    lex_fraction=valid.float().mean(-1)
    lex_depth=(w*depth/8).sum(-1)
    stat=torch.stack((lex_fraction,lex_depth,(w*lex_age).sum(-1)),-1)
    output=dict(base=p[keep],full_vocab=full_lp[keep].exp(),lex_token=lex_token[keep],lex_vote=w[keep])
    for seed,s in copy.items():
        a,b=q/s["scale"][0],pool/s["scale"][1]
        v=torch.cat((a,b,a*b,stat),-1)@s["weight"]+s["bias"]
        mass=BOUND*v.sigmoid()*valid.any(-1)
        output[f"mass_{seed}"]=mass[keep]

    pos_depth=torch.zeros((len(raw),TARGETS,keys.shape[1]),device=raw.device)
    pos_depth.scatter_add_(-1,(lex-1).clamp_min(0),depth.float()*valid)
    dot=torch.bmm(F.normalize(short,dim=-1),F.normalize(keys,dim=-1).transpose(1,2))
    silu=torch.bmm(F.normalize(F.silu(short),dim=-1),F.normalize(F.silu(keys),dim=-1).transpose(1,2))
    prod=torch.bmm(F.normalize(short.square(),dim=-1),F.normalize(keys.square(),dim=-1).transpose(1,2))
    entropy=-(p*lp).sum(-1)/6
    peak=lp.amax(-1)/8
    for arm,matrix in (("dot",dot),("silu",silu),("product",dot+.25*prod)):
        ix=select(matrix,near,far)
        address=ix+1
        admissible=torch.cat((near.gather(-1,ix[...,:16]),far.gather(-1,ix[...,16:])),-1)
        assert torch.all(~admissible|(address<current))
        tok=raw[batch,address]
        value_lp=lp.gather(-1,tok)
        dep=pos_depth.gather(-1,ix)/8
        a=(current-address).float().log2()/10
        match=((tok[...,None]==lex_token[...,None,:])&valid[...,None,:]).any(-1)
        repeat=((tok[...,None]==tok[...,None,:])&admissible[...,None,:]).float().mean(-1)
        raw_rank=10*matrix.gather(-1,ix)
        f=torch.stack((raw_rank/10,a,value_lp.clamp_min(-36)/10,repeat,match.float(),dep),-1)
        gate=torch.stack((entropy,peak,lex_fraction,lex_depth,(match&admissible).float().mean(-1),
                          (repeat*admissible).mean(-1),(f[...,0]*admissible).mean(-1),(f[...,2]*admissible).mean(-1)),-1)
        prefix=arm+"_"
        output.update({prefix+"x":f[keep],prefix+"gate":gate[keep],prefix+"token":tok[keep],
                       prefix+"valid":admissible[keep]})
    return output
