"""Training and document-paired scoring for the sealed native pretraining pilot."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ordered_context import MODES, Native, choose_bank, edits, loss_outputs
from native_tape import TARGETS, sha, write

SEEDS = (710831,710839,710857)
AGES = (0,32,256,1024)
BATCH = 32
STRATA = ("all","support","unsupported","far_only","local_and_far","deep","disputed","paired_edit")
METRICS = ("targets","loss","local_body_loss","removed","sham","restored","dose","far_weight","gate")


def state_hash(net):
    h = hashlib.sha256()
    for k,v in net.state_dict().items():
        h.update(k.encode()+b"\0")
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def data(root, role, device):
    receipt = json.loads((root / "receipt.json").read_text())
    spec = receipt["roles"][role]
    path = root / f"{role}.npz"
    assert sha(path)==spec["sha256"]
    with np.load(path,allow_pickle=False) as arr:
        result = (torch.from_numpy(arr["raw"]).to(device), torch.from_numpy(arr["bank"].astype(np.int16)).to(device),
                  torch.from_numpy(arr["docs"]).to(device))
    return result, sha(root / "receipt.json")


@torch.inference_mode()
def assess(net, dataset):
    net.eval()
    raw, bank, groups = dataset
    stats = {}
    max_sham = max_restore = 0.
    for i in range(0,len(raw),BATCH):
        r = raw[i:i+BATCH].long()
        b = bank[i:i+BATCH].long()
        y = r[:,-TARGETS:]
        with torch.autocast(r.device.type,dtype=torch.bfloat16,enabled=r.is_cuda):
            logp,read = net(r,b)
            nll,base,_ = loss_outputs(logp,y,read)
            vv, aa, dd = choose_bank(r,b,"fixed")
            valid = dd>0
            gold = (vv==y.unsqueeze(-1)) & valid
            far = aa>128
            near_gold = (gold & ~far).any(dim=-1)
            far_gold = (gold & far).any(dim=-1)
            hit = near_gold | far_gold
            deep = (dd>=4).any(dim=-1)
            first = valid.long().argmax(dim=-1,keepdim=True)
            conflict = ((vv!=vv.gather(-1,first)) & valid).any(dim=-1)
            match=(gold & far).any(dim=-1) & (~gold & valid & far).any(dim=-1)
            zero=torch.zeros_like(nll)
            values=(zero,)*6 if read is None else edits(logp,y,read)
            dose,rem,sham,restored,far_weight,alpha=values
            max_sham=max(max_sham,float(sham.abs().max()))
            max_restore=max(max_restore,float(restored.abs().max()))
            columns=torch.stack((torch.ones_like(nll),nll,base,rem,sham,restored,dose,far_weight,alpha),dim=-1)
            rows=torch.stack(((torch.ones_like(hit)),hit,~hit,far_gold & ~near_gold,far_gold & near_gold,
                              deep,conflict,match),dim=-1)
            summary=(columns.double().unsqueeze(-2)*rows.unsqueeze(-1)).sum(dim=1).cpu().numpy()
        for gid,item in zip(groups[i:i+BATCH].tolist(),summary,strict=True):
            stats.setdefault(gid,np.zeros_like(item))[:] += item
    counts=np.stack(list(stats.values())).sum(axis=0)
    return dict(groups={str(k):v.tolist() for k,v in sorted(stats.items())},strata=STRATA,metrics=METRICS,
                nll=float(counts[0,1]/counts[0,0]),max_sham=max_sham,max_restore=max_restore)


def fit(tape,out,seed,mode,device,smoke=False):
    train,tape_sha=data(tape,"train",device)
    dev,_=data(tape,"validation",device)
    net=Native(mode,seed).to(device)
    initial=state_hash(net.body)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,betas=(.9,.95),weight_decay=.01)
    ages=(0,2) if smoke else AGES
    order=np.random.default_rng(seed).permutation(len(train[0]))[:ages[-1]*BATCH]
    assert len(order)==ages[-1]*BATCH
    order_sha=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest()
    order=torch.as_tensor(order,device=device)
    if smoke:
        dev=tuple(x[:64] for x in dev)
    optimizer_seconds=0.
    trace={}
    raw,bank,_=train
    since_eval=[]
    for age in range(ages[-1]+1):
        if age in ages:
            metrics=assess(net,dev)
            checkpoint=out / f"{seed}-{mode}-{age}.pt"
            torch.save(net.state_dict(),checkpoint)
            trace[str(age)]=dict(sha256=sha(checkpoint),dev=metrics,targets=age*BATCH*TARGETS,
                                 train_nll_since_last=None if not since_eval else float(torch.stack(since_eval).mean()),
                                 memory=[] if net.memory.weights is None else net.memory.weights.tolist(),
                                 source_weight=None if not hasattr(net.memory,"source_weight") else net.memory.source_weight.item(),
                                 measured_optimizer_seconds=optimizer_seconds)
            since_eval=[]
        if age==ages[-1]:
            break
        net.train()
        ix=order[age*BATCH:(age+1)*BATCH]
        x=raw[ix].long()
        b=bank[ix].long()
        started=perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
            lp,read=net(x,b)
            loss=loss_outputs(lp,x[:,-TARGETS:],read)[0].mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if device.type=="cuda":
            torch.cuda.synchronize()
        optimizer_seconds+=perf_counter()-started
        since_eval.append(loss.detach())
    receipt=dict(seed=seed,mode=mode,initial=initial,order=order_sha,tape=tape_sha,trace=trace,
                 parameters=sum(p.numel() for p in net.parameters()),
                 gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None)
    write(out/f"fit-{seed}-{mode}.json",receipt)


def held(tape,out,seed,mode,device):
    lock=json.loads((out/"QUALIFIED.json").read_text())
    parent=out/f"fit-{seed}-{mode}.json"
    assert sha(parent)==lock["fit"][parent.name]
    fit=json.loads(parent.read_text())
    dataset,tape_sha=data(tape,"test",device)
    assert tape_sha==fit["tape"]==lock["tape"]
    ckpt=out/f"{seed}-{mode}-{AGES[-1]}.pt"
    assert sha(ckpt)==fit["trace"][str(AGES[-1])]["sha256"]
    net=Native(mode,seed).to(device)
    net.load_state_dict(torch.load(ckpt,weights_only=True,map_location=device))
    write(out/f"test-{seed}-{mode}.json",dict(seed=seed,mode=mode,fit=sha(parent),tape=tape_sha,
                                            qualification=sha(out/"QUALIFIED.json"),held=assess(net,dataset)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role",choices=("fit","held","smoke"))
    cli.add_argument("tape",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("seed",type=int,choices=SEEDS)
    cli.add_argument("mode",choices=MODES)
    cli.add_argument("--device",default="cuda")
    a=cli.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    a.out.mkdir(parents=True,exist_ok=True)
    target=torch.device(a.device)
    if a.role=="held":
        held(a.tape,a.out,a.seed,a.mode,target)
    else:
        fit(a.tape,a.out,a.seed,a.mode,target,smoke=a.role=="smoke")
