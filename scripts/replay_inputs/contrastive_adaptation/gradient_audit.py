"""Document-paired measure of the signed gradient at three opened checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from adapt import BLOCKS,initialized,restore,score_batch
from score_cross import pretrained_cache
from train import SEEDS,read,sha,write

AGES=(0,128,1024)
PARTS=("independent","contrast","joint","wrong")


def audit(root,seed,device):
    seal_path=root/f"seed-{seed}/seal.json"
    seal=json.loads(seal_path.read_text())
    fit_path=root/"fit-source.json"
    if sha(fit_path)!=seal["fit_source"]:
        raise ValueError("audit fit source changed")
    tape,groups=read(root,json.loads(fit_path.read_text()),"dev")
    model,params=initialized(root,seed,device)
    coeff=pretrained_cache(device)
    labels=np.unique(groups)
    picks={}
    for key in labels:
        sid=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],"big")
        rng=np.random.default_rng(sid)
        choices=np.flatnonzero(groups==key)
        picks[key]=np.sort(rng.choice(choices,2,replace=False))
    layers=np.concatenate([np.full(q.numel(),block,np.int32) for block,(l,r) in zip(BLOCKS,zip(params[::2],params[1::2]))
                           for q in (l,r)])
    if len(layers)!=36864:
        raise ValueError("invalid gradient grouping")
    rec={"checkpoint_seal":sha(seal_path),"fit_source":sha(fit_path),"ages":{}}
    for age in AGES:
        p=root/f"seed-{seed}/retained-{age}.pt"
        if sha(p)!=seal["arms"]["retained"]["checkpoints"][str(age)]["sha256"]:
            raise ValueError("gradient checkpoint changed")
        restore(model,torch.load(p,weights_only=True,map_location="cpu"))
        all_=[]
        stats={}
        for name in labels:
            loss,trace=score_batch(model,tape,picks[name],device,coeff,False)
            contrast=loss["retained"]-loss["independent"]
            joint=trace["joint_correct"]
            wrong=trace["different_record_only"]
            torch.testing.assert_close(contrast[~(joint|wrong)],torch.zeros_like(contrast[~(joint|wrong)]),rtol=0,atol=0)
            objectives=(loss["independent"].mean(),contrast.mean(),(contrast*joint).mean(),(contrast*wrong).mean())
            rows=[]
            for i,obj in enumerate(objectives):
                qs=torch.autograd.grad(obj,params,retain_graph=i<len(objectives)-1)
                rows.append(torch.cat([q.detach().flatten() for q in qs]).cpu().numpy().astype(np.float64))
            data=np.stack(rows)
            np.testing.assert_allclose(data[1],data[2]+data[3],atol=1e-8,rtol=1e-3)
            all_.append(data)
            stats[name]={"target_count":int(contrast.numel()),"supported":int(trace["support"].sum()),
                         "joint":int(joint.sum()),"wrong":int(wrong.sum()),"gram":(data@data.T).tolist()}
        combined=np.stack(all_).mean(0)
        rec["ages"][str(age)]={"documents":stats,"aggregate_gram":(combined@combined.T).tolist(),
                               "by_layer":{str(k):(combined[:,layers==k]@combined[:,layers==k].T).tolist() for k in BLOCKS}}
    d=root/f"seed-{seed}/gradient-audit.json"
    write(d,rec)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",required=True,type=int,choices=SEEDS)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    torch.set_num_threads(2)
    audit(a.root,a.seed,torch.device(a.device))
