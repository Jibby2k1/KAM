"""Train matched causal byte readers and score fixed duplicate-record interventions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from byte_model import SEEDS, build, initial_sha
from driver import read_tape
from raw_base import amp, parameter_count

AGES=(0,64,256,512)
BATCH=32
WIDTH=128
PICKS=8
ARMS=("ordinary","flat","grouped")
N=AGES[-1]*BATCH
DOSES=(1,4,16)
SLICES=("all","conflict","helpful","misleading","unanimous")


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def save_json(path, doc):
    with path.open("x") as stream:
        json.dump(doc,stream,indent=2,sort_keys=True,allow_nan=False)
        stream.write("\n")


def candidate_tape(x):
    """x contains observed inputs only, never an unobserved next byte."""
    length=x.shape[1]
    cols=torch.arange(length,device=x.device)
    start=x[:, :, None]==x[:,None,:]
    common=start
    strength=start.to(torch.int16)
    for _ in range(5):
        common=start & F.pad(common[:,:-1,:-1],(1,0,1,0),value=False)
        strength=strength+common
    legal=(cols[:,None]-cols[None,:]>=6) & (strength>=2)
    priority=torch.where(legal,strength*WIDTH+cols,0).to(torch.int32)
    ranks,ix=priority.topk(PICKS,dim=-1,sorted=True)
    mask=ranks>0
    ix=torch.where(mask,ix,torch.zeros_like(ix))
    values=x.gather(1,torch.clamp(ix+1,max=length-1).flatten(1)).reshape_as(ix)
    values=torch.where(mask,values,torch.zeros_like(values))
    lengths=(ranks//WIDTH).float()
    distance=(cols[:,None]-ix).clamp(min=0).float()/WIDTH
    # Selection uses only the visible suffix and the query's row-relative position.
    suffix=x*104729+F.pad(x[:,:-1],(1,0))*65537+cols*1009
    pool=mask.sum(2)
    chosen=suffix.remainder(pool.clamp(min=1)).unsqueeze(-1)
    copy_value=values.gather(2,chosen).squeeze(2)
    distinct=(mask & (values!=copy_value.unsqueeze(-1))).any(2)
    available=pool>0
    maximum=lengths[:,:,0]/6
    fraction=pool.float()/PICKS
    vis=torch.stack((torch.ones_like(maximum),maximum,fraction,maximum*fraction,distance[:,:,0]*available),-1)
    return dict(values=values,lengths=lengths,dist=distance,mask=mask,chosen=chosen,
                copy_value=copy_value,conflict=distinct,available=available,visible=vis,offsets=ix)


def probabilities(coeffs, native_logits, targets, cache, arm):
    native=F.log_softmax(native_logits.float(),dim=-1)
    if arm=="ordinary":
        scale=torch.exp((cache["visible"]@coeffs).clamp(-2,2))
        return F.log_softmax(native_logits.float()*scale[:,:,None],dim=-1).gather(2,targets[:,:,None]).squeeze(2), None
    score=F.softplus(coeffs[0])*(cache["lengths"]-2) - F.softplus(coeffs[1])*cache["dist"]
    score=score.masked_fill(~cache["mask"],-1e4)
    exp=(score-score.amax(2,keepdim=True)).exp()*cache["mask"]
    normalized=exp/exp.sum(2,keepdim=True).clamp(min=1)
    raw_gate=coeffs[2]+coeffs[3]*cache["visible"][:,:,1]+coeffs[4]*cache["visible"][:,:,2]
    # Select a consistent inclusive derivative at zero across Torch versions.
    gate=torch.where(raw_gate>=0,raw_gate,torch.zeros_like(raw_gate))
    gate=torch.where(gate<=.75,gate,torch.full_like(gate,.75))
    gate=gate*cache["available"]
    mem=(normalized*(cache["values"]==targets[:,:,None])).sum(2)
    winning=normalized.gather(2,cache["chosen"]).squeeze(2)
    clone_class=(normalized*(cache["values"]==cache["copy_value"][:,:,None])).sum(2)
    base=native.gather(2,targets[:,:,None]).squeeze(2)
    return base,(mem,winning,clone_class,gate,cache["copy_value"]==targets)


def mixture(base, parts, arm, dose):
    if parts is None:
        return -base, torch.zeros_like(base)
    mem,winning,clone_class,gate,copy_is_true=parts
    delta=(dose-1)*winning
    pull=(delta/(1+delta)) if arm=="flat" else torch.zeros_like(delta)
    # Mixture in log space with a nonzero derivative when the gate starts at zero.
    memory=mem+pull*(copy_is_true.float()-mem)
    ratio=memory*torch.exp((-base).clamp(max=65))
    loss=-base-torch.log1p(gate*(ratio-1))
    tv=gate*pull*(1-clone_class)
    return loss,tv


def fixture(device):
    x=torch.tensor([[97,98,110,9,10,11,12,97,98,113,7,8,9,10,97,98,0,12]],device=device)
    cache=candidate_tape(x)
    assert cache["mask"][0,15,:2].all() and cache["conflict"][0,15]
    assert cache["offsets"][0,15,:2].tolist()==[8,1]
    assert cache["values"][0,15,:2].tolist()==[113,110]
    for j in (15,16):
        edit=x.clone()
        edit[:,j+1:]=99
        c2=candidate_tape(edit)
        for k in cache:
            torch.testing.assert_close(cache[k][:,:j+1],c2[k][:,:j+1],atol=0,rtol=0)
    coeff=torch.zeros(5,device=device,requires_grad=True)
    logit=torch.arange(256,device=device,dtype=torch.float32)[None,None].expand(1,x.shape[1],-1)/64
    targets=torch.full_like(x,110)
    log0, p=probabilities(coeff,logit,targets,cache,"flat")
    flat0,_=mixture(log0,p,"flat",1)
    ordinary,_=probabilities(coeff,logit,targets,cache,"ordinary")
    torch.testing.assert_close(flat0,-ordinary,atol=0,rtol=0)
    flat0.mean().backward()
    assert coeff.grad[2].abs()>0
    with torch.no_grad():
        coeff[2]=.5
        base, parts=probabilities(coeff,logit,targets,cache,"flat")
        one,_=mixture(base,parts,"flat",1)
        cloned,tv=mixture(base,parts,"flat",16)
        restored,_=mixture(base,parts,"grouped",16)
        torch.testing.assert_close(restored,one,atol=0,rtol=0)
        assert tv[0,15]>0 and cloned[0,15]!=one[0,15]
        chosen=cache["chosen"][0,15].item()
        row=cache["values"][0,15,:2].tolist()
        gamma=F.softplus(coeff[0])
        beta=F.softplus(coeff[1])
        logits=gamma*(cache["lengths"][0,15,:2]-2)-beta*cache["dist"][0,15,:2]
        expanded_idx=[0,1]+[chosen]*15
        values=F.one_hot(torch.tensor([row[i] for i in expanded_idx],device=device),256).float()
        repeated=(torch.softmax(logits[expanded_idx],0)[:,None]*values).sum(0)
        expected=-torch.log(.5*base[0,15].exp()+.5*repeated[110])
        torch.testing.assert_close(cloned[0,15],expected,atol=1e-6,rtol=1e-6)
        copy_counts=torch.tensor([expanded_idx.count(i) for i in expanded_idx],device=device)
        scaled=(torch.softmax(logits[expanded_idx]-copy_counts.log(),0)[:,None]*values).sum(0)
        expected=-torch.log(.5*base[0,15].exp()+.5*scaled[110])
        torch.testing.assert_close(restored[0,15],expected,atol=1e-6,rtol=1e-6)
    return dict(causal_suffix=True,exact_restore=True,active_gate_gradient=True,
                expanded_copy_equivalence=True,identity_at_zero=True)


def model(seed,device):
    return build(seed,"dot","local6").to(device),nn.Parameter(torch.zeros(5,device=device))


def fit(tape,out,seed,arm,device):
    data,tape_sha=read_tape(tape,("train",))
    raw=data["train"][0]
    order=np.random.default_rng(seed+17429).permutation(len(raw))[:N]
    rows=torch.from_numpy(raw[order]).to(device)
    net,coeff=model(seed,device)
    parameters=[*net.parameters(),coeff]
    optimizer=torch.optim.AdamW([dict(params=net.parameters(),weight_decay=.01),dict(params=[coeff],weight_decay=0.)],
                                lr=.001, fused=device.type=="cuda")
    stage=out/f"{arm}-{seed}"
    stage.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    initial=initial_sha(net)
    snapshots={}
    for step in range(AGES[-1]+1):
        if step in AGES:
            checkpoint=stage/f"{step}.pt"
            torch.save(dict(model=net.state_dict(),coeff=coeff.detach().cpu()),checkpoint)
            snapshots[str(step)]=file_sha(checkpoint)
        if step==AGES[-1]:
            break
        batch=rows[step*BATCH:(step+1)*BATCH].long()
        x,y=batch[:,:-1],batch[:,1:]
        cache=candidate_tape(x)
        with amp(device):
            logits=net(x)
        base,parts=probabilities(coeff,logits,y,cache,arm)
        copies=torch.where(torch.arange(BATCH,device=device)%2==0,4,1)[:,None]
        loss,_=mixture(base,parts,arm,copies)
        optimizer.zero_grad(set_to_none=True)
        loss.mean().backward()
        torch.nn.utils.clip_grad_norm_(parameters,1.)
        optimizer.step()
    save_json(stage/"receipt.safe.json",dict(arm=arm,seed=seed,tape=tape_sha,initial=initial,
          selection=sha256(order.astype("<u4").tobytes()).hexdigest(),
          targets=N*WIDTH,params=parameter_count(net)+coeff.numel(),checkpoints=snapshots,
          seconds=perf_counter()-start))


def seal(tape,panel,out,path):
    bad=[]
    receipts=[]
    for seed in SEEDS:
        tasks=[]
        for arm in ARMS:
            stage=out/f"{arm}-{seed}"
            item=json.loads((stage/"receipt.safe.json").read_text())
            assert item["targets"]==N*WIDTH and (item["arm"],item["seed"])==(arm,seed)
            assert item["checkpoints"]=={str(a):file_sha(stage/f"{a}.pt") for a in AGES}
            tasks.append(item)
        for k in ("initial","selection","tape","params","targets"):
            if len({r[k] for r in tasks})!=1:
                bad.append((seed,k))
        receipts.extend(tasks)
    assert not bad,bad
    save_json(path,dict(receipts=receipts,panel=file_sha(panel/"panel.safe.json"),
                        tape=file_sha(tape/"tape.safe.json"),protocol=file_sha(Path(__file__).with_name("PROTOCOL.md"))))


def grouped(rows,source):
    groups,ids=np.unique(source,return_inverse=True)
    return torch.as_tensor(ids,dtype=torch.long),[int(g) for g in groups]


@torch.inference_mode()
def held(tape,panel,out,pins,seed,arm,device,destination):
    sealed=json.loads(pins.read_text())
    receipt=next(r for r in sealed["receipts"] if (r["seed"],r["arm"])==(seed,arm))
    assert sealed["panel"]==file_sha(panel/"panel.safe.json")
    assert sealed["tape"]==file_sha(tape/"tape.safe.json")
    meta=json.loads((panel/"panel.safe.json").read_text())
    for name,digest in meta["files"].items():
        assert file_sha(panel/name)==digest
    known,recorded=read_tape(tape,("test",))
    assert recorded==receipt["tape"]
    data={"wiki":known["test"],
          "pg19":(np.load(panel/"rows.npy",allow_pickle=False),np.load(panel/"groups.npy",allow_pickle=False))}
    report={}
    for a in AGES:
        net,coeff=model(seed,device)
        ck=out/f"{arm}-{seed}"/f"{a}.pt"
        assert file_sha(ck)==receipt["checkpoints"][str(a)]
        snapshot=torch.load(ck,weights_only=True,map_location="cpu")
        net.load_state_dict(snapshot["model"])
        coeff.copy_(snapshot["coeff"].to(device))
        net.eval()
        model_report={}
        for name,(items,sources) in data.items():
            ids,groups=grouped(items,sources)
            sums=np.zeros((len(groups),len(DOSES),len(SLICES),4),dtype=np.float64)
            for off in range(0,len(items),BATCH):
                b=torch.from_numpy(items[off:off+BATCH]).to(device).long()
                x,y=b[:,:-1],b[:,1:]
                caches=candidate_tape(x)
                masks=torch.stack((torch.ones_like(y,dtype=torch.bool),caches["conflict"],
                   caches["conflict"] & (caches["copy_value"]==y),
                   caches["conflict"] & (caches["copy_value"]!=y),
                   caches["available"] & ~caches["conflict"]),dim=2)
                with amp(device):
                    logits=net(x)
                base,parts=probabilities(coeff,logits,y,caches,arm)
                gate=torch.zeros_like(y,dtype=torch.float32) if parts is None else parts[3]
                clean,_=mixture(base,parts,arm,1)
                for i,dose in enumerate(DOSES):
                    loss,tv=mixture(base,parts,arm,dose)
                    if arm=="flat":
                        restored,_=mixture(base,parts,"grouped",dose)
                        assert torch.equal(restored,clean)
                    else:
                        assert torch.equal(loss,clean)
                    assert torch.all(tv[~caches["conflict"]]<1e-6)
                    vals=torch.stack((loss,tv,gate,torch.ones_like(tv)),dim=2)
                    compiled=(masks.unsqueeze(-1)*vals.unsqueeze(2)).sum(1,dtype=torch.float64).cpu().numpy()
                    np.add.at(sums[:,i],ids[off:off+BATCH].numpy(),compiled)
            model_report[name]=dict(groups=groups,tallies=sums.tolist())
        report[str(a)]=dict(coefficients=coeff.cpu().tolist(),sources=model_report)
    save_json(destination,dict(seed=seed,arm=arm,ages=report,seal=file_sha(pins),
        columns=["nll","tv","gate","count"],doses=list(DOSES),slices=list(SLICES)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fixture","fit","seal","held"))
    p.add_argument("--tape",type=Path)
    p.add_argument("--panel",type=Path)
    p.add_argument("--root",type=Path)
    p.add_argument("--seal",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a=p.parse_args()
    device=torch.device(a.device)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if a.mode=="fixture":
        save_json(a.output,fixture(device))
    elif a.mode=="fit":
        fit(a.tape,a.root,a.seed,a.arm,device)
    elif a.mode=="seal":
        seal(a.tape,a.panel,a.root,a.output)
    else:
        held(a.tape,a.panel,a.root,a.seal,a.seed,a.arm,device,a.output)
