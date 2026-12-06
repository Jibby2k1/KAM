"""Matched subword pretraining with fixed checkpoints and grouped likelihood."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from model import MODES, VOCAB, Model, loss_outputs
from prepare import TARGETS, WINDOW, sha_file

SEEDS=(220517,220531,220549)
BATCH=8
AGES=(0,64,256,1024,2048)
DEV=256


def read(path):
    return json.loads(path.read_text())


def write(path,payload):
    path.write_text(json.dumps(payload,indent=2,sort_keys=True,allow_nan=False)+"\n")


def inputs(tape,bank,role,device):
    file=tape/f"{role}.npz"
    spec=read(tape/"receipt.json")["roles"][role]
    assert sha_file(file)==spec["sha256"]
    pre=read(bank/"receipt.json")
    assert pre["tape"]==sha_file(tape/"receipt.json")
    p=bank/f"{role}.npy"
    assert sha_file(p)==pre["roles"][role]["hash"]
    with np.load(file,allow_pickle=False) as d:
        return torch.from_numpy(d["tokens"].astype(np.int32)).to(device),                torch.from_numpy(np.load(p,allow_pickle=False)).to(device), d["hosts"]


def vocab_bytes(path,device):
    data=read(path)
    vocab=data["model"]["vocab"]
    a=np.zeros(VOCAB,dtype=np.int32)
    for text,i in vocab.items():
        a[i]=len(text)
    assert a.min()>0
    return torch.from_numpy(a).to(device)


def hash_body(net):
    h=hashlib.sha256()
    for k,v in net.state_dict().items():
        if not k.startswith("memory."):
            h.update(k.encode()+b"\0")
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def assess(net,sample,byte_count):
    net.eval()
    tokens,bank,hosts=sample
    stats={}
    max_sham=0.
    max_restore=0.
    for i in range(0,len(tokens),BATCH):
        x,k=tokens[i:i+BATCH].long(),bank[i:i+BATCH].long()
        y=x[:,-TARGETS:]
        with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
            lp,r=net(x,k)
            loss,base,hit=loss_outputs(lp,y,r)
            columns=[torch.ones_like(loss),byte_count[y],loss,base]
            if hit is not None:
                _,active,vote,alpha=r
                step=torch.arange(WINDOW-TARGETS,WINDOW,device=x.device)
                far=(step[None,:,None]-k[...,0]>128)&active
                gold=hit&far
                rivals=~hit&far
                values=r[0]
                index=rivals.long().argmax(-1,keepdim=True)
                decoy=values.gather(-1,index)
                wrong_donor=rivals&(values!=decoy)
                right_mass=(vote*gold).sum(-1)
                wrong_mass=(vote*wrong_donor).sum(-1)
                shared=torch.minimum(right_mass,wrong_mass)
                qualified=shared>0
                prior=(1-alpha)*(-base).exp()
                decoy_is_target=(decoy.squeeze(-1)==y)
                def edit(donor,total,restore=False):
                    shifted=vote*donor*(shared/total.clamp_min(1e-30)).unsqueeze(-1)
                    current=((vote-shifted)*hit).sum(-1)
                    returned=(shifted*hit).sum(-1) if restore else shifted.sum(-1)*decoy_is_target
                    return -(prior+alpha*(current+returned)).log()-loss
                removed=edit(gold,right_mass)
                sham=edit(wrong_donor,wrong_mass)
                restored=edit(gold,right_mass,True)
                max_sham=max(max_sham,float(sham[qualified].abs().max()) if qualified.any() else 0.)
                max_restore=max(max_restore,float(restored[qualified].abs().max()) if qualified.any() else 0.)
                columns.extend([hit.any(-1),qualified,torch.where(qualified,removed,0.),
                                (vote*far).sum(-1),alpha])
            row=torch.stack(columns,dim=-1).double().sum(1).cpu().numpy()
        for g,a in zip(hosts[i:i+BATCH],row,strict=True):
            stats.setdefault(str(g),np.zeros_like(a))[:] += a
    total=np.stack(list(stats.values())).sum(0)
    names=["targets","bytes","nll","body_nll"]
    if len(total)>4:
        names+=["hits","paired_targets","correct_edit_loss","far_mass","alpha"]
    return dict(groups={k:v.tolist() for k,v in sorted(stats.items())},columns=names,
                nll=float(total[2]/total[0]),bits_per_byte=float(total[2]/total[1]/math.log(2)),
                max_sham=max_sham,max_restore=max_restore)


def fit(root,out,seed,mode,smoke):
    device=torch.device("cuda")
    train=inputs(root/"tape",root/"bank","train",device)
    dev=inputs(root/"tape",root/"bank","validation",device)
    order=np.random.default_rng(seed)
    idx=np.concatenate([order.permutation(len(train[0])) for _ in range(2)])
    assert len(idx)==AGES[-1]*BATCH
    order_hash=hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest()
    idx=torch.as_tensor(idx,device=device)
    take=np.random.default_rng(448121).permutation(len(dev[0]))[:(16 if smoke else DEV)]
    dev=tuple(x[take] for x in dev)
    target_bytes=vocab_bytes(root/"tokenizer.json",device)
    model=Model(mode,seed).to(device)
    initial=hash_body(model)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,betas=(.9,.95),weight_decay=.01)
    ages=(0,2) if smoke else AGES
    r={}
    seconds=0.
    for step in range(ages[-1]+1):
        if step in ages:
            report=assess(model,dev,target_bytes)
            path=out/f"{seed}-{mode}-{step}.pt"
            torch.save(model.state_dict(),path)
            r[str(step)]=dict(result=report,sha256=sha_file(path),targets=step*BATCH*TARGETS,
                decoder_tokens=step*BATCH*(WINDOW-1 if mode=="wide" else 256),
                optimizer_seconds=seconds,memory_peak_bytes=torch.cuda.max_memory_allocated(device),
                history_coefficient=model.memory.history_weight.item() if model.memory is not None
                                    and hasattr(model.memory,"history_weight") else None)
        if step==ages[-1]:
            break
        model.train()
        opt.param_groups[0]["lr"]=.001* min(1.,(step+1)/64.)*(.15+.85*(1+math.cos(math.pi*step/AGES[-1]))/2)
        use=idx[step*BATCH:(step+1)*BATCH]
        x,b=train[0][use].long(),train[1][use].long()
        start=perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type,dtype=torch.bfloat16):
            p,v=model(x,b)
            loss=loss_outputs(p,x[:,-TARGETS:],v)[0].mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        torch.cuda.synchronize()
        seconds+=perf_counter()-start
    write(out/f"fit-{seed}-{mode}.json",dict(seed=seed,mode=mode,
          tape=sha_file(root/"tape"/"receipt.json"),bank=sha_file(root/"bank"/"receipt.json"),
          initial=initial,order=order_hash,parameters=sum(p.numel() for p in model.parameters()),
          torch_version=torch.__version__,gpu=torch.cuda.get_device_name(device),trace=r))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("phase",choices=("fit","smoke"))
    ap.add_argument("root",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("seed",type=int,choices=SEEDS)
    ap.add_argument("mode",choices=MODES)
    a=ap.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    a.out.mkdir(exist_ok=True,mode=0o700)
    fit(a.root,a.out,a.seed,a.mode,a.phase=="smoke")
