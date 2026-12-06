"""Causal dot context features at an explicit absolute position anchor."""
import numpy as np
import torch
from torch.nn import functional as F
from capture import LOCAL,logits
from capture_complement import select
from prepare import TARGETS
from readout import BOUND,start,weights


def nested_fields(model,dec,embed,basis,copy,tokens,addresses,anchor):
    width=tokens.shape[1]
    offset=anchor-width
    raw=torch.as_tensor(tokens.astype(np.int64),device="cuda")
    lex,depth=torch.as_tensor(addresses.astype(np.int64),device="cuda").unbind(-1)
    valid=depth>0
    current=torch.arange(width-TARGETS,width,device=raw.device)[None,:,None]
    batch=torch.arange(len(raw),device=raw.device)[:,None,None]
    y=raw[:,-TARGETS:]
    pos=torch.arange(1,width-1,device=raw.device)[None,None,:]
    age=current-pos
    near=(age>0)&(age<=128)
    far=age>128
    assert torch.all(~valid|((lex>0)&(lex<current)))
    short=logits(model,raw[:,-LOCAL-1:-1],anchor-LOCAL-1)[:,-TARGETS:].float()
    whole=logits(model,raw[:,:-1],offset).float()
    keys=whole[:,:-1]
    lp=F.linear(short,dec).log_softmax(-1)
    full=F.linear(whole[:,-TARGETS:],dec).log_softmax(-1).gather(-1,y[...,None]).squeeze(-1)
    local=lp.gather(-1,y[...,None]).squeeze(-1)
    p=lp.exp()
    lex_token=raw[batch,lex]
    lex_mask=(lex_token==y[...,None])&valid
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
    output=dict(local=local,full=full,lex_hit=lex_mask.any(-1),lex_count=valid.sum(-1))
    for seed,s in copy.items():
        a,b=q/s["scale"][0],pool/s["scale"][1]
        v=torch.cat((a,b,a*b,stat),-1)@s["weight"]+s["bias"]
        mass=BOUND*v.sigmoid()*valid.any(-1)
        output[f"copy_{seed}"]=((1-mass)*local.exp()+mass*(w*lex_mask).sum(-1)).log()
        output[f"mass_{seed}"]=mass

    pos_depth=torch.zeros((len(raw),TARGETS,keys.shape[1]),device=raw.device)
    pos_depth.scatter_add_(-1,(lex-1).clamp_min(0),depth.float()*valid)
    dot=torch.bmm(F.normalize(short,dim=-1),F.normalize(keys,dim=-1).transpose(1,2))
    entropy=-(p*lp).sum(-1)/6
    peak=lp.amax(-1)/8
    for arm,matrix in (("dot",dot),):
        ix=select(matrix,near,far)
        address=ix+1
        assert torch.all(address<current) and torch.all(current-address[...,:16]<=128)
        assert torch.all(current-address[...,16:]>128)
        tok=raw[batch,address]
        value_lp=lp.gather(-1,tok)
        dep=pos_depth.gather(-1,ix)/8
        a=(current-address).float().log2()/10
        match=((tok[...,None]==lex_token[...,None,:])&valid[...,None,:]).any(-1)
        support=tok==y[...,None]
        repeat=(tok[...,None]==tok[...,None,:]).float().mean(-1)
        raw_rank=10*matrix.gather(-1,ix)
        f=torch.stack((raw_rank/10,a,value_lp.clamp_min(-36)/10,repeat,match.float(),dep),-1)
        gate=torch.stack((entropy,peak,lex_fraction,lex_depth,match.float().mean(-1),
                          repeat.mean(-1),f[...,0].mean(-1),f[...,2].mean(-1)),-1)
        prefix=arm+"_"
        output.update({prefix+"x":f,prefix+"gate":gate,prefix+"token":tok})
        output[prefix+"gold"]=support
        output[prefix+"position"]=address
    return output
