"""Held 2×2 trained body/head crossing, without training or endpoint selection."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from joint_source import Native
from joint_train import AGES, BATCH, SEEDS, data, loss_outputs
from native_tape import TARGETS, sha, write

ARMS=("query","source")


def read(path):
    return json.loads(path.read_text())


def states(root,seed,device,seal):
    arm={}
    for key in ARMS:
        fit_path=root/"run"/f"fit-{seed}-{key}.json"
        assert sha(fit_path)==seal["fit"][fit_path.name]
        fit=read(fit_path)
        path=root/"run"/f"{seed}-{key}-{AGES[-1]}.pt"
        assert sha(path)==fit["trace"][str(AGES[-1])]["sha256"]
        arm[key]=torch.load(path,weights_only=True,map_location=device)
    return arm


def load_cells(state,seed,device):
    models={}
    for decoder,head in itertools.product(ARMS,repeat=2):
        x=Native(head,seed).to(device)
        x.load_state_dict({k:v for k,v in state[decoder].items() if k.startswith("body.")}
                          | {k:v for k,v in state[head].items() if k.startswith("memory.")})
        models[decoder+":"+head]=x.eval()
    return models


@torch.inference_mode()
def evaluate(models,dataset):
    raw, bank, groups = dataset
    sums={}
    labels=[]
    for i in range(0,len(raw),BATCH):
        r,b=raw[i:i+BATCH].long(),bank[i:i+BATCH].long()
        y=r[:,-TARGETS:]
        values={"targets":torch.ones_like(y)}
        bodies={}
        with torch.autocast(r.device.type,dtype=torch.bfloat16,enabled=r.is_cuda):
            for name,model in models.items():
                p,readout=model(r,b)
                loss,body,_=loss_outputs(p,y,readout)
                values[name]=loss
                decoder=name.split(":")[0]
                if decoder in bodies:
                    torch.testing.assert_close(bodies[decoder],body,rtol=0,atol=0)
                bodies[decoder]=body
        q,src=bodies["query"],bodies["source"]
        qq,qs,sq,ss=[values[x] for x in ("query:query","query:source","source:query","source:source")]
        values.update(decoder=(qq-sq+qs-ss)/2,head=(qq-qs+sq-ss)/2,
                      interaction=(sq-ss)-(qq-qs),local_decoder=q-src)
        torch.testing.assert_close(values["decoder"]+values["head"],qq-ss,atol=1e-6,rtol=0)
        labels=list(values)
        a=torch.stack(list(values.values()),2).double().sum(1).cpu().numpy()
        for gid,row in zip(groups[i:i+BATCH].tolist(),a,strict=True):
            sums.setdefault(str(gid),np.zeros_like(row))[:] += row
    return dict(labels=labels,groups={k:v.tolist() for k,v in sorted(sums.items())})


def run(root,native,signed,ext,seed,device):
    sp=root/"run"/"QUALIFIED.json"
    seal=read(sp)
    model=load_cells(states(root,seed,device,seal),seed,device)
    records={}
    for title,tape,role in (("wikitext",native/"tape","test"),("wiki",signed/"tape","wiki"),
                           ("gutenberg",ext/"tape","book"),("fedreg",ext/"tape","fr")):
        ds,digest=data(tape,role,device)
        assert digest==seal["tests"][title]
        records[title]=evaluate(model,ds)
    write(root/"run"/f"cross-{seed}.json",dict(seed=seed,seal=sha(sp),results=records))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("root","native","signed","transfer"):
        p.add_argument(k,type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(a.root,a.native,a.signed,a.transfer,a.seed,torch.device("cuda"))
