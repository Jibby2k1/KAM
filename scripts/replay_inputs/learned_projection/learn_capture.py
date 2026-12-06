"""Capture matched channels in a trained and a fixed random decoder basis."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear
from transformers import AutoModelForCausalLM

from capture import BATCH, LOCAL, logits
from prepare import TARGETS, WINDOW, sha_file
from readout import BOUND, SEEDS, read, start, weights, write
from state_capture import earlier_occurrences
from teacher.oracle import select, states


RANK=48


def load_model(prior):
    path=prior/"checkpoint"/"model.safetensors"
    h=read(prior/"CHECKPOINT_LOCK.json")["files"][path.name]["sha256"]
    assert sha_file(path)==h
    model=AutoModelForCausalLM.from_pretrained(prior/"checkpoint",local_files_only=True,
             dtype=torch.bfloat16,attn_implementation="sdpa").eval().cuda()
    return model,h


@torch.inference_mode()
def prepare(prior,previous,root):
    model,checkpoint=load_model(prior)
    tokens,_,_=select(prior,previous,"train",689503)
    data=[]
    for begin in range(0,len(tokens),8):
        _,_,d=states(model,tokens[begin:begin+8])
        data.append(d.reshape(-1,d.shape[-1]))
    d=torch.cat(data)
    eig,vec=torch.linalg.eigh(d.T@d)
    shape=d.shape[-1],RANK
    random=np.linalg.qr(np.random.default_rng(389017).standard_normal(shape))[0].astype("float32")
    p=root/"basis.npz"
    np.savez(p,pca=vec[:,-RANK:].cpu().numpy(),random=random)
    write(root/"basis.json",dict(sha256=sha_file(p),checkpoint=checkpoint,targets=len(d),
           train=sha_file(prior/"tape"/"receipt.json"),energy=float(eig[-RANK:].sum()/eig.sum())))


def role_paths(prior,root,role):
    if role in ("train","validation"):
        return prior/"tape",prior/"bank","validation" if role=="validation" else "train"
    base=root/"temporal" if role=="temporal" else root
    return base/"fresh_tape",base/"fresh_bank","fresh"


def batch(model,dec,bases,embeds,copy,raw_np,address,teacher):
    raw=torch.as_tensor(raw_np.astype(np.int64),device="cuda")
    small=logits(model,raw[:,-LOCAL-1:-1],WINDOW-LOCAL-1)[:,-TARGETS:].float()
    big=logits(model,raw[:,:-1],0).float()
    y=raw[:,-TARGETS:]
    loc,depth=torch.as_tensor(address.astype(np.int64),device="cuda").unbind(-1)
    valid=depth>0
    t=torch.arange(WINDOW-TARGETS,WINDOW,device=raw.device)[None,:,None]
    assert torch.all(~valid|((loc<t)&(loc>0)))
    rows=torch.arange(len(raw),device=raw.device)[:,None,None]
    token=raw[rows,loc]
    alt=earlier_occurrences(raw_np)[rows,loc]
    changed=(alt>=0)&valid
    alt=torch.where(changed,alt,loc)
    assert torch.all(~changed|((alt<loc)&(token==raw[rows,alt])))
    age=(t-loc).clamp_min(1).float().log2()/10
    initial=start(dict(depth=depth.cpu().numpy(),age=(t-loc).cpu().numpy()))
    flat_valid=valid.cpu().numpy().reshape(-1,valid.shape[-1])
    lex=weights(dict(valid=flat_valid),initial.reshape(flat_valid.shape))
    w=torch.as_tensor(lex.reshape(valid.shape),dtype=torch.float32,device="cuda")
    mean_age=(w*age).sum(-1,keepdim=True)
    dev=age-mean_age
    rel=w*dev/((w*dev.square()).sum(-1,keepdim=True).sqrt().clamp_min(.035))
    stats=torch.stack((valid.float().mean(-1),(w*depth/8).sum(-1),mean_age.squeeze(-1)),-1)
    supporting=(token==y[...,None])&valid
    share=(w*supporting).sum(-1)
    full=linear(big[:,-TARGETS:],dec).log_softmax(-1).gather(-1,y[...,None]).squeeze(-1)
    local=linear(small,dec).log_softmax(-1).gather(-1,y[...,None]).squeeze(-1)
    result=dict(short=small,y=y,local=local,full=full,hit=supporting.any(-1),
                sham_weight=(w*changed).sum(-1),copy_share=share,active=valid.any(-1))
    base_p=local.exp()
    result["fixed_copy"]=((1-.025*result["active"])*base_p+.025*share).log()
    def pool(v,coefficients):
        return (v*coefficients[...,None]).sum(-2)
    for name,basis in bases.items():
        projected=big@basis
        src,other,static=projected[rows,loc],projected[rows,alt],embeds[name][token]
        q=small@basis
        identity=pool(static,w)
        prefix=dict(q=q,identity=identity,idtrend=pool(static,rel),state=pool(src,w),
                    trend=pool(src,rel),sham=pool(other,w),shamtrend=pool(other,rel))
        if teacher:
            prefix["target"]=projected[:,-TARGETS:]-q
        result.update({name+"_"+k:v for k,v in prefix.items()})
        if name=="random":
            for seed,c in copy.items():
                qq,ii=q/c["scale"][0],identity/c["scale"][1]
                gate=torch.cat((qq,ii,qq*ii,stats),-1)@c["weight"]+c["bias"]
                a=BOUND*gate.sigmoid()*result["active"]
                result[f"copy_{seed}"]=((1-a)*base_p+a*share).log()
    return result


@torch.inference_mode()
def run(prior,previous,root,role,smoke):
    model,checkpoint=load_model(prior)
    rc=read(root/"basis.json")
    assert sha_file(root/"basis.npz")==rc["sha256"] and checkpoint==rc["checkpoint"]
    with np.load(root/"basis.npz",allow_pickle=False) as z:
        bases={k:torch.as_tensor(z[k],device="cuda") for k in z.files}
    dec=model.get_output_embeddings().weight.float()
    embeds={k:model.get_input_embeddings().weight.float()@b for k,b in bases.items()}
    copy={}
    sealed=read(previous/"SEALED.json")
    for seed in SEEDS:
        path=previous/"fits"/f"{seed}.json"
        assert sha_file(path)==sealed["fits"][str(seed)]
        d=read(path)["arms"]["adaptive"]["state"]
        copy[seed]=dict(scale=d["scale"],weight=torch.as_tensor(d["gate.weight"][0],device="cuda"),
                        bias=d["gate.bias"][0])
    tape,bank,name=role_paths(prior,root,role)
    stamp,bank_rc=read(tape/"receipt.json"),read(bank/"receipt.json")
    tp,bp=tape/f"{name}.npz",bank/f"{name}.npy"
    assert sha_file(tape/"receipt.json")==bank_rc["tape"]
    assert sha_file(tp)==stamp["roles"][name]["sha256"] and sha_file(bp)==bank_rc["roles"][name]["hash"]
    with np.load(tp,allow_pickle=False) as f:
        raw,groups=f["tokens"],f["hosts"]
    addresses=np.load(bp,allow_pickle=False)
    if smoke:
        raw,groups,addresses=raw[:16],groups[:16],addresses[:16]
    teacher=True
    output={}
    for j in range(0,len(raw),BATCH):
        sample,a=raw[j:j+BATCH],addresses[j:j+BATCH]
        out=batch(model,dec,bases,embeds,copy,sample,a,teacher)
        if smoke:
            altered=sample.copy()
            altered[:,-16:]=(altered[:,-16:].astype(np.int64)+9)%model.config.vocab_size
            alt=batch(model,dec,bases,embeds,copy,altered,a,teacher)
            for k in out:
                if k in ("y","local","full","hit","fixed_copy","copy_share") or k.startswith("copy_"):
                    continue
                torch.testing.assert_close(out[k][:,:-16],alt[k][:,:-16],rtol=0,atol=1e-6)
        for k,v in out.items():
            arr=v.cpu().numpy()
            assert np.isfinite(arr).all()
            if arr.ndim==3:
                arr=arr.astype("float16")
            elif k=="y":
                arr=arr.astype("uint16")
            output.setdefault(k,[]).append(arr.reshape(-1,*arr.shape[2:]))
    folder=root/("smoke" if smoke else "features")
    folder.mkdir(exist_ok=True)
    path=folder/f"{role}.npz"
    np.savez(path,group=np.repeat(groups,TARGETS),**{k:np.concatenate(v) for k,v in output.items()})
    write(folder/f"{role}.json",dict(sha256=sha_file(path),targets=len(raw)*TARGETS,groups=len(set(groups)),
          basis=rc["sha256"],checkpoint=checkpoint,tape=sha_file(tape/"receipt.json"),
          bank=sha_file(bank/"receipt.json"),copy=sha_file(previous/"SEALED.json"),
          capture=sha_file(Path(__file__)),gpu=torch.cuda.get_device_name()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("prior","previous","root"):
        p.add_argument(k,type=Path)
    p.add_argument("role",choices=("basis","train","validation","web","temporal"))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    if a.role=="basis":
        prepare(a.prior,a.previous,a.root)
    else:
        run(a.prior,a.previous,a.root,a.role,a.smoke)
