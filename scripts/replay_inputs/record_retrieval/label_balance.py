"""Exhaust every payload assignment on fixed held table addresses."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from model import ARMS
from panel import A, WIDTH, digest, make, verify
from run import AGES, SEEDS, build, metrics, parsed, symbolic, write


def all_panels(n=128):
    original=make(np.random.default_rng(624877),n,WIDTH,"test",True)
    verify(original,"test")
    words, _, gold, sham, slots = original
    assignments=np.array([[(k>>i)&1 for i in range(4)] for k in range(8)],dtype=np.uint8)
    assert len({tuple(p) for p in assignments}|{tuple(1-p) for p in assignments})==16
    types={"balanced":assignments.sum(-1)==2,
           "unbalanced":assignments.sum(-1)!=2,
           "uniform":assignments.sum(-1)==0}
    result={}
    for name,mask in types.items():
        columns=np.flatnonzero(mask)
        k=len(columns)
        arr=np.repeat(words[:,:,None,:,:],k,axis=2)
        vals=np.repeat(slots[:,:,None,:],k,axis=2)
        aa,bb,cc,dd=(np.arange(n)[:,None,None,None],np.arange(4)[None,:,None,None],
                     np.arange(k)[None,None,:,None],vals)
        arr[:,:,:,0,:][aa,bb,cc,dd]=A+assignments[columns][None,None,:,:]
        arr[:,:,:,1,:][aa,bb,cc,dd]=A+1-assignments[columns][None,None,:,:]
        y=np.take_along_axis(arr,np.broadcast_to(gold[:,:,None,None,None],(n,4,k,2,1)),axis=-1)
        y=y[...,0]-A
        names=(np.repeat(gold[:,:,None],k,axis=2).reshape(n,4*k),
               np.repeat(sham[:,:,None],k,axis=2).reshape(n,4*k),vals.reshape(n,4*k,4))
        item=(arr.reshape(n,4*k,2,WIDTH),y.reshape(n,4*k,2),*names)
        assert np.array_equal(item[0][:,:,0,-32:],item[0][:,:,1,-32:])
        assert np.array_equal(item[1][:,:,0]+item[1][:,:,1],np.ones((n,4*k)))
        result[name]=item
    return result


def run(root,seed):
    device=torch.device("cuda")
    all_sets=all_panels()
    panels={name:parsed(panel,device) for name,panel in all_sets.items()}
    data={"panel_hashes":{k:digest(v) for k,v in all_sets.items()},
          "pairs":{k:int(v[0].shape[0]*v[0].shape[1]) for k,v in all_sets.items()},
          "symbolic":{k:symbolic(v) for k,v in panels.items()},"arms":{}}
    own=root/"rows"/str(seed)
    provenance=json.loads((own/"fit.safe.json").read_text())
    for arm in ARMS:
        net=build(seed,arm).to(device)
        trajectory={}
        for age in AGES:
            ck=torch.load(own/f"{arm}-{age}.pt",weights_only=True,map_location="cpu")
            assert (ck["seed"],ck["step"],ck["arm"],ck["train_sha256"])==(
                seed,age,arm,provenance["seals"]["train"])
            net.load_state_dict(ck["weights"])
            with torch.inference_mode():
                out=net.forced(torch.tensor([0,1],device=device))
                raw=(out[:,1]-out[:,0]).tolist()
            trajectory[age]={"forced_payload_margins":raw,
                             "eval":{name:metrics(net,p,False) for name,p in panels.items()}}
        data["arms"][arm]=trajectory
    write(root/f"balance-{seed}.safe.json",data)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.set_num_threads(1)
    run(a.root,a.seed)
