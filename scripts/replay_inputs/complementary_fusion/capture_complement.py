"""Store strictly causal candidate features and immutable lexical baseline votes."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from capture import BATCH,LOCAL,logits
from learn_capture import load_model,role_paths
from prepare import TARGETS,WINDOW,sha_file
from readout import BOUND,SEEDS,read,start,weights,write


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


def fields(model,dec,embed,basis,copy,tokens,addresses):
    raw=torch.as_tensor(tokens.astype(np.int64),device="cuda")
    lex,depth=torch.as_tensor(addresses.astype(np.int64),device="cuda").unbind(-1)
    valid=depth>0
    current=torch.arange(WINDOW-TARGETS,WINDOW,device=raw.device)[None,:,None]
    batch=torch.arange(len(raw),device=raw.device)[:,None,None]
    y=raw[:,-TARGETS:]
    pos=torch.arange(1,WINDOW-1,device=raw.device)[None,None,:]
    age=current-pos
    near=(age>0)&(age<=128)
    far=age>128
    assert torch.all(~valid|((lex>0)&(lex<current)))
    short=logits(model,raw[:,-LOCAL-1:-1],WINDOW-LOCAL-1)[:,-TARGETS:].float()
    whole=logits(model,raw[:,:-1],0).float()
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
    stable=-age.float().expand_as(pos_depth)
    dot=torch.bmm(F.normalize(short,dim=-1),F.normalize(keys,dim=-1).transpose(1,2))
    silu=torch.bmm(F.normalize(F.silu(short),dim=-1),F.normalize(F.silu(keys),dim=-1).transpose(1,2))
    prod=torch.bmm(F.normalize(short.square(),dim=-1),F.normalize(keys.square(),dim=-1).transpose(1,2))
    extended=stable+10000*(pos_depth>0)+500*pos_depth
    entropy=-(p*lp).sum(-1)/6
    peak=lp.amax(-1)/8
    for arm,matrix in (("dot",dot),("silu",silu),("product",dot+.25*prod),
                      ("recency",stable),("wider_lexical",extended)):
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
        if arm in ("recency","wider_lexical"):
            raw_rank=-.35*a*10
            if arm=="wider_lexical":
                raw_rank=raw_rank+.70*dep*8
        else:
            raw_rank=10*matrix.gather(-1,ix)
        f=torch.stack((raw_rank/10,a,value_lp.clamp_min(-36)/10,repeat,match.float(),dep),-1)
        gate=torch.stack((entropy,peak,lex_fraction,lex_depth,match.float().mean(-1),
                          repeat.mean(-1),f[...,0].mean(-1),f[...,2].mean(-1)),-1)
        prefix=arm+"_"
        output.update({prefix+"x":f,prefix+"gate":gate,prefix+"token":tok})
        output[prefix+"gold"]=support
    return output


@torch.inference_mode()
def run(prior,previous,learned,study,role,smoke):
    model,model_hash=load_model(prior)
    b,copy=archived_copy(prior,previous,learned)
    dec=model.get_output_embeddings().weight.float()
    embed=model.get_input_embeddings().weight.float()@b
    tape,bank,key=role_paths(prior,study,role)
    p=tape/f"{key}.npz"
    a=bank/f"{key}.npy"
    tr,br=read(tape/"receipt.json"),read(bank/"receipt.json")
    assert sha_file(p)==tr["roles"][key]["sha256"] and sha_file(a)==br["roles"][key]["hash"]
    assert br["tape"]==sha_file(tape/"receipt.json")
    with np.load(p,allow_pickle=False) as ds:
        raw,group=ds["tokens"],ds["hosts"]
    addresses=np.load(a,allow_pickle=False)
    if smoke:
        raw,group,addresses=raw[:16],group[:16],addresses[:16]
    values={}
    for i in range(0,len(raw),BATCH):
        tokens,ad=raw[i:i+BATCH],addresses[i:i+BATCH]
        returned=fields(model,dec,embed,b,copy,tokens,ad)
        if smoke:
            future=tokens.copy()
            future[:,-16:]=(future[:,-16:].astype(np.int64)+11)%model.config.vocab_size
            altered=fields(model,dec,embed,b,copy,future,ad)
            for k in returned:
                torch.testing.assert_close(returned[k][:,:-16],altered[k][:,:-16],rtol=0,atol=1e-6)
        for k,t in returned.items():
            v=t.cpu().numpy()
            assert np.isfinite(v).all()
            if k.endswith(("_x","_gate")):
                v=v.astype("float16")
            if k.endswith("_token"):
                v=v.astype("uint16")
            values.setdefault(k,[]).append(v.reshape(-1,*v.shape[2:]))
    target=study/("smoke" if smoke else "features")
    target.mkdir(exist_ok=True)
    p=target/f"{role}.npz"
    np.savez(p,group=np.repeat(group,TARGETS),**{k:np.concatenate(v) for k,v in values.items()})
    write(target/f"{role}.json",dict(sha256=sha_file(p),checkpoint=model_hash,groups=len(set(group)),
         targets=len(raw)*TARGETS,copy=sha_file(previous/"SEALED.json"),tape=sha_file(tape/"receipt.json"),
         bank=sha_file(bank/"receipt.json"),code=sha_file(Path(__file__)),gpu=torch.cuda.get_device_name()))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("prior","previous","learned","study"):
        parser.add_argument(k,type=Path)
    parser.add_argument("role",choices=("train","validation","web","temporal"))
    parser.add_argument("--smoke",action="store_true")
    a=parser.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.prior,a.previous,a.learned,a.study,a.role,a.smoke)
