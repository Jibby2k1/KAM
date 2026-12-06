"""Matched ordinary-nll continuation using sealed small-model weights and order."""
import argparse
import hashlib
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from complement_model import target_loss
from fit_capacity import AGES as ORIGIN_STEPS, SEEDS, case_name, model
from joint_factor_receiver import JointFactorReceiver
from prepare import TARGETS, sha_file
from train import inputs, read, write

WIDTHS=(192,288)
ARMS=("factorized","mixture")
BATCH=8
STEPS=(0,128,512,1024,2048)


def origin(parent, width, seed, device, training):
    study=parent/"capacity_scale"
    seal=study/"SEALED.json"
    fixed=read(seal)
    name=case_name(width,"dot",seed)
    record=study/"runs"/f"{name}.json"
    assert fixed["fits"][name]==sha_file(record)
    fit=read(record)
    stop=str(ORIGIN_STEPS[-1])
    state=study/"runs"/f"{name}-{stop}.pt"
    assert sha_file(state)==fit["age_marks"][stop]["sha256"]
    net=model("dot",width,seed,training=training).to(device)
    net.load_state_dict(torch.load(state,weights_only=True,map_location="cpu"))
    return net,seal,state


def learning_rate(step):
    progress=step/(STEPS[-1]-1)
    return .00015*min(1.,(step+1)/32)*(.2+.8*(1+math.cos(math.pi*progress))/2)


@torch.inference_mode()
def measure(net, adjust, data):
    net.eval()
    n=0
    total=np.zeros(5)
    for i in range(0,len(data[0]),BATCH):
        x,b=(v[i:i+BATCH].long() for v in data[:2])
        truth=x[:,-TARGETS:]
        with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
            lp,cache=net(x,b)
            q,origin=adjust(lp,cache,truth)
        old=(cache["old"]==truth[...,None]) & cache["valid"]
        hit=(cache["new"]==truth[...,None]).any(-1)
        total+=np.asarray([float(z.sum()) for z in (-q.double().log(),-origin.double().log(),
             -lp.gather(-1,truth[...,None]).double().squeeze(-1),hit,hit & ~old.any(-1))])
        n+=truth.numel()
    return dict(total_targets=n,nll=total[0]/n,global_uncorrected_nll=total[1]/n,
                body_nll=total[2]/n,hits=int(total[3]),new_hits=int(total[4]))


def fit(parent, out, width, seed, arm, smoke=False):
    device=torch.device("cuda")
    tape,bank=parent/"capacity_scale"/"tape",parent/"capacity_scale"/"bank"
    net,seal,checkpoint=origin(parent,width,seed,device,training=True)
    fixed=read(seal)
    assert sha_file(tape/"receipt.json")==fixed["tape"] and sha_file(bank/"receipt.json")==fixed["bank"]
    qualified=out.parent/f"JOINT_FACTOR_{width}_QUALIFIED.json"
    qualification=read(qualified)
    assert qualification["seal"]==sha_file(seal) and qualification["module"]==sha_file(Path(__file__).with_name("joint_factor_receiver.py"))
    assert all(row["params"]==16 for row in qualification["results"].values())
    readout=JointFactorReceiver(arm).to(device)
    opt=torch.optim.AdamW([*net.parameters(),*readout.parameters()],lr=.00015,betas=(.9,.95),weight_decay=.01)
    raw,banks,_=inputs(tape,bank,"train",device)
    dev=inputs(tape,bank,"validation",device)
    n_dev=16 if smoke else 256
    indices=np.random.default_rng(970447).permutation(len(dev[0]))[:n_dev]
    dev=tuple(z[indices] for z in dev)
    schedule=(0,3) if smoke else STEPS
    order=np.random.default_rng(seed).permutation(len(raw))[:schedule[-1]*BATCH].astype("<i8")
    assert len(order)==schedule[-1]*BATCH
    chosen=torch.as_tensor(order,device=device)
    name=f"{width}-{seed}-{arm}"
    folder=out/name
    folder.mkdir(parents=True,exist_ok=False)
    updates=0.
    records={}
    for step in range(schedule[-1]+1):
        if step in schedule:
            m=measure(net,readout,dev)
            state=folder/f"step-{step}.pt"
            partial=state.with_suffix(".tmp")
            torch.save(dict(decoder=net.state_dict(),receiver=readout.state_dict()),partial)
            partial.replace(state)
            records[str(step)]=dict(**m,sha256=sha_file(state),exposure=step*BATCH*TARGETS,
                                    optimizer_seconds=updates,gpu_peak=torch.cuda.max_memory_allocated(device))
        if step==schedule[-1]:
            break
        net.train()
        opt.param_groups[0]["lr"]=learning_rate(step)
        torch.cuda.synchronize()
        now=perf_counter()
        at=chosen[step*BATCH:(step+1)*BATCH]
        x,b=raw[at].long(),banks[at].long()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            lp,cache=net(x,b)
            q,q0=readout(lp,cache,x[:,-TARGETS:])
            loss=-q.log().mean()
        if step==0:
            original=target_loss(lp,cache,x[:,-TARGETS:])[0]
            torch.testing.assert_close(-q.log(),original,rtol=0,atol=3e-6)
        assert torch.isfinite(loss)
        loss.backward()
        clip=torch.nn.utils.clip_grad_norm_([*net.parameters(),*readout.parameters()],1.)
        assert torch.isfinite(clip)
        opt.step()
        torch.cuda.synchronize()
        updates+=perf_counter()-now
    write(folder/"receipt.json",dict(width=width,seed=seed,arm=arm,checkpoints=records,
             params=sum(p.numel() for p in net.parameters())+16,
             order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),origin=sha_file(checkpoint),seal=sha_file(seal),
             tape=fixed["tape"],bank=fixed["bank"],qual=sha_file(qualified),fit_code=sha_file(Path(__file__)),
             protocol=sha_file(out.parent/"JOINT_FACTOR_PROTOCOL.md"),gpu=torch.cuda.get_device_name(),
             torch=torch.__version__,smoke=smoke))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("parent",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("width",type=int,choices=WIDTHS)
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("arm",choices=ARMS)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    fit(a.parent,a.out,a.width,a.seed,a.arm,a.smoke)
