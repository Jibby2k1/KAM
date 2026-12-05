"""Matched auxiliary WikiText word losses with fixed ordinary pretraining."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import torch
from torch.nn import functional as F

from byte_model import AGES, ARCH, BATCH, SEEDS, WIDTH, build, fixture, initial_sha
from cue_score import aggregate, measure
from driver import clock, fixture_tape, read_tape, score
from raw_base import amp, atomic_json, parameter_count

FRONTS = ("local6","recurrent")
MODES = ("ordinary","intact","erased")
AUX_BATCH = 8


def aux_arrays(path, taped, smoke):
    desc=json.loads((path/"aux.safe.json").read_text())
    archive=path/"train-cues.npz"
    assert desc["tape_sha256"]==taped and desc["registered_source_gate"]
    assert sha256(archive.read_bytes()).hexdigest()==desc["wire_sha256"]
    with np.load(archive,allow_pickle=False) as f:
        data={k:f[k] for k in f.files}
    n=desc["count"]
    assert n==len(data["index"]) and len(set(data["index"]))==n
    if not smoke:
        assert n>=1024
    a,b=data["intact_cue"],data["erased_cue"]
    assert a.shape==b.shape==(n,WIDTH+1) and a.dtype==b.dtype==np.uint8
    lb,ub=data["start"],data["end"]
    x=np.arange(WIDTH+1)[None,:]
    assert ((lb>=32)&(ub>lb)&(ub<=WIDTH)&(ub-lb>=5)&(ub-lb<=12)).all()
    assert ((a!=b) & (x >= lb[:,None]-17)).sum()==0
    mask=(x[:,1:]>=lb[:,None])&(x[:,1:]<ub[:,None])
    assert (mask.sum(1)==ub-lb).all()
    return data,mask,desc["wire_sha256"]


def indices(n,k,seed):
    rng=np.random.default_rng(seed+593291)
    step=np.concatenate([rng.permutation(n) for _ in range((k+n-1)//n)])[:k]
    return step,sha256(step.astype("<u4").tobytes()).hexdigest()


def fit(tape, aux, root, seed, front, mode, device, smoke):
    ages=(0,1,3) if smoke else AGES
    source,tape_pin=read_tape(tape,("train","validation"),smoke)
    array=source["train"][0]
    ordered=np.random.default_rng(seed).permutation(len(array))
    fit_pin=sha256(ordered.astype("<u4").tobytes()).hexdigest()
    training=torch.from_numpy(array[ordered]).to(device)
    v=source["validation"][0]
    val_idx=np.random.default_rng(283291).permutation(len(v))[:768 if not smoke else 32]
    validation=torch.from_numpy(v[val_idx]).to(device)
    aux_data,mask,aux_pin=aux_arrays(aux,tape_pin,smoke)
    absolute=aux_data["index"]
    assert ((absolute>=0)&(absolute<len(array))).all()
    for key in ("intact_cue","erased_cue"):
        assert (((aux_data[key][:,1:]!=array[absolute,1:])&mask).sum()==0)
    sample,order_pin=indices(len(mask),AUX_BATCH*ages[-1],seed)
    aux_rows=torch.from_numpy(aux_data["erased_cue" if mode=="erased" else "intact_cue"][sample]).to(device)
    aux_mask=torch.from_numpy(mask[sample]).to(device)
    if not smoke:
        assert len(training)==4096*BATCH
    place=root/str(seed)/front/mode
    place.mkdir(parents=True,exist_ok=False)
    outputs={}
    for arm in ARCH:
        net=build(seed,arm,front).to(device)
        model_pin=initial_sha(net)
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01,fused=device.type=="cuda")
        records={}
        elapsed=0.
        start=clock(device)
        aux_trace=[]
        for step in range(ages[-1]+1):
            if step in ages:
                elapsed+=clock(device)-start
                nll,geometry=score(net,validation,device,geometry=True)
                records[step]={"validation_nll":float(nll.mean()/WIDTH),"geometry":geometry,
                               "optimizer_seconds":elapsed}
                if aux_trace:
                    records[step]["recent_aux_loss"]=torch.stack(aux_trace[-min(64,len(aux_trace)):]).mean().item()
                path=place/f"{arm}-{step}.pt"
                tmp=path.with_suffix(".pending")
                torch.save({"weights":net.state_dict(),"stamp":(seed,front,mode,arm,step,tape_pin,fit_pin,aux_pin,order_pin)},tmp)
                tmp.replace(path)
                start=clock(device)
            if step==ages[-1]:
                break
            net.train()
            a=training[step*BATCH:(step+1)*BATCH].long()
            b=aux_rows[step*AUX_BATCH:(step+1)*AUX_BATCH].long()
            m=aux_mask[step*AUX_BATCH:(step+1)*AUX_BATCH]
            opt.zero_grad(set_to_none=True)
            with amp(device):
                logits=net(torch.cat((a[:,:-1],b[:,:-1]),dim=0))
            normal=F.cross_entropy(logits[:BATCH].float().flatten(0,1),a[:,1:].flatten())
            e=F.cross_entropy(logits[BATCH:].float().flatten(0,1),b[:,1:].flatten(),reduction="none")
            aux_nll=(e*m.flatten()).sum()/m.sum()
            (normal+(0.0 if mode=="ordinary" else .25)*aux_nll).backward()
            opt.step()
            aux_trace.append(aux_nll.detach())
        assert torch.isfinite(torch.stack(aux_trace)).all()
        outputs[arm]={"initial_sha256":model_pin,"trainable_parameters":parameter_count(net),"ages":records}
        print(seed,front,mode,arm,records[ages[-1]],flush=True)
    assert outputs["kam"]["initial_sha256"]==outputs["live_qk"]["initial_sha256"]
    atomic_json(place/"fit.safe.json",
        {"arms":outputs,"tape_sha256":tape_pin,"ordinary_order":fit_pin,"auxiliary_source":aux_pin,
         "auxiliary_order":order_pin,"ordinary_targets":len(array)*WIDTH,
         "auxiliary_target_slots":int(mask[sample].sum()),"auxiliary_windows":len(sample)})


def wire_rows(path,digest):
    assert sha256(path.read_bytes()).hexdigest()==digest
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def held(tape, fresh, history, root, seed, front, mode, device, smoke):
    ages=(0,1,3) if smoke else AGES
    main,tape_pin=read_tape(tape,("test",),smoke)
    rows,groups=main["test"]
    windows=torch.from_numpy(rows).to(device)
    _ids,inverse=np.unique(groups,return_inverse=True)
    count=np.bincount(inverse)*WIDTH
    p=root/str(seed)/front/mode
    fit=json.loads((p/"fit.safe.json").read_text())
    assert fit["tape_sha256"]==tape_pin
    sources={}
    manifests={}
    for path,original,target in ((fresh,"fresh","fresh"),(history,"test","historical")):
        manifest=json.loads((path/"cue.safe.json").read_text())
        assert manifest["tape_sha256"]==tape_pin and manifest["roles"][original]["capacity_passed"]
        parameters=manifest["roles"][original]
        sources[target]=wire_rows(path/f"{original}.npz",parameters["wire_sha256"])
        manifests[target]=parameters
    outputs={}
    for arm in ARCH:
        times={}
        for age in ages:
            net=build(seed,arm,front).to(device).eval()
            ck=torch.load(p/f"{arm}-{age}.pt",weights_only=True,map_location="cpu")
            assert ck["stamp"]==(seed,front,mode,arm,age,tape_pin,fit["ordinary_order"],fit["auxiliary_source"],fit["auxiliary_order"])
            net.load_state_dict(ck["weights"])
            nll,_=score(net,windows,device)
            history_results={}
            for name,w in sources.items():
                patches=(age in (256,1024,4096) or (smoke and age==3))
                change,first=measure(net,w,device,front,patches)
                history_results[name]=aggregate(w,change,first)
            times[age]={"ordinary":{"nll":float(nll.mean()/WIDTH),
                                   "loss_per_article":np.bincount(inverse,weights=nll).tolist()},
                        "cue":history_results}
        outputs[arm]=times
    atomic_json(p/"held.safe.json",{"tape_sha256":tape_pin,"ordinary_targets_per_article":count.tolist(),
                                    "cue_roles":manifests,"arms":outputs})


def smoke_test(data, aux, fresh, history):
    fixture()
    for path in (data,aux,fresh,history):
        path.mkdir(parents=True,exist_ok=False)
    fixture_tape(data)
    t=(data/"tape.safe.json").read_bytes()
    h=sha256(t).hexdigest()
    source=np.load(data/"train-bytes.npy",allow_pickle=False)[:5]
    alt=source.copy()
    alt[:,15]^=1
    path=aux/"train-cues.npz"
    np.savez_compressed(path,index=np.arange(5,dtype=np.int32),start=np.full(5,96,dtype=np.uint8),
                        end=np.full(5,101,dtype=np.uint8),intact_cue=source,erased_cue=alt)
    atomic_json(aux/"aux.safe.json",{"tape_sha256":h,"registered_source_gate":True,
                                    "count":5,"wire_sha256":sha256(path.read_bytes()).hexdigest()})
    for p,name in ((fresh,"fresh"),(history,"test")):
        wire=p/f"{name}.npz"
        np.savez_compressed(wire,groups=np.arange(5,dtype=np.int32),lengths=np.full(5,5,np.uint8),
                            distances=np.full(5,88,np.uint8),clean=source,cue=alt,sham=source)
        atomic_json(p/"cue.safe.json",{"tape_sha256":h,"roles":{name:{"capacity_passed":True,
                    "groups":5,"items":5,"wire_sha256":sha256(wire.read_bytes()).hexdigest()}}})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("role",choices=("fixture","fixture_cuda","fit","held"))
    for n in ("tape","aux","fresh","historical","out"):
        p.add_argument(n,type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("front",choices=FRONTS)
    p.add_argument("mode",choices=MODES)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    smoke=args.role.startswith("fixture")
    d=torch.device("cpu" if args.role=="fixture" else "cuda")
    sdpa=torch.nn.attention.SDPBackend
    with torch.nn.attention.sdpa_kernel(sdpa.MATH if d.type=="cpu" else sdpa.FLASH_ATTENTION):
        if smoke:
            smoke_test(args.tape,args.aux,args.fresh,args.historical)
        if smoke or args.role=="fit":
            fit(args.tape,args.aux,args.out,args.seed,args.front,args.mode,d,smoke)
        if smoke or args.role=="held":
            held(args.tape,args.fresh,args.historical,args.out,args.seed,args.front,args.mode,d,smoke)
