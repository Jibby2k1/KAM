"""Freeze independent tape and evaluate unchanged jointly trained checkpoints."""
import argparse
import json
from pathlib import Path

from native_tape import sha, write

ROLES=("book","fr")
SEEDS=(710831,710839,710857)
ARMS=("short","affine","query","source")


def read(path):
    return json.loads(path.read_text())


def provenance(root,joint,native):
    registered=read(joint/"run"/"QUALIFIED.json")
    tape=read(root/"tape"/"receipt.json")
    nsha=sha(native/"tape"/"receipt.json")
    assert registered["tape"]==tape["original"]==nsha
    assert tape["sources"]==sha(root/"clean-receipt.json")
    assert set(tape["roles"])==set(ROLES)
    for role,a in tape["roles"].items():
        assert a["articles"]==8 and a["targets"]==32768
        assert a["sha256"]==sha(root/"tape"/f"{role}.npz")
    locked_count=native/"run"/"count-fit.json"
    assert read(locked_count)["tape"]==nsha
    return dict(prior=sha(joint/"run"/"QUALIFIED.json"),tape=sha(root/"tape"/"receipt.json"),
           prior_fit=registered["fit"],protocol=sha(root/"PROTOCOL.md"),
           scorer=sha(Path(__file__)),count=sha(locked_count),eval=registered["eval"])


def evaluate(root,joint,params,seed,mode):
    import torch
    from joint_eval import counterfactual
    from joint_train import AGES, Native, assess, data

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    device=torch.device("cuda")
    fit=joint/"run"/f"fit-{seed}-{mode}.json"
    digest=sha(fit)
    assert params["prior_fit"][fit.name]==digest
    checkpoint=joint/"run"/f"{seed}-{mode}-{AGES[-1]}.pt"
    assert sha(checkpoint)==read(fit)["trace"][str(AGES[-1])]["sha256"]
    net=Native(mode,seed).to(device)
    net.load_state_dict(torch.load(checkpoint,weights_only=True,map_location=device))
    net.eval()
    detail={}
    for key in ROLES:
        sample,h=data(root/"tape",key,device)
        assert h==params["tape"]
        d=assess(net,sample)
        if mode=="source":
            d["context_counterfactual"]=counterfactual(net,sample)
        detail[key]=d
    dest=root/"run"
    dest.mkdir(exist_ok=True,mode=0o700)
    write(dest/f"fresh-{seed}-{mode}.json",dict(fit=digest,seal=sha(root/"CONFIRM.json"),
          seed=seed,mode=mode,scores=detail))


def count(root,native,params):
    import numpy as np
    from native_count import losses,raw,train
    model=train(raw(native/"tape","train")[0])
    config=read(native/"run"/"count-fit.json")
    d={}
    for role in ROLES:
        x,g=raw(root/"tape",role)
        by_byte=list(losses(model,x,config["strength"],config["order"]))[-1]
        d[role]=dict(nll=float(by_byte.mean()),byte_perplexity=float(np.exp(by_byte.mean())),
          groups={str(k):[int(by_byte[g==k].size),float(by_byte[g==k].sum())] for k in np.unique(g)})
    write(root/"count.json",dict(seal=sha(root/"CONFIRM.json"),selection=params["count"],roles=d))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("seal","eval","count"))
    for k in ("root","joint","native"):
        p.add_argument(k,type=Path)
    p.add_argument("seed",nargs="?",type=int,choices=SEEDS)
    p.add_argument("arm",nargs="?",choices=ARMS)
    a=p.parse_args()
    result=provenance(a.root,a.joint,a.native)
    seal=a.root/"CONFIRM.json"
    if a.phase=="seal":
        assert not seal.exists()
        write(seal,result)
    else:
        assert read(seal)==result
        if a.phase=="eval":
            evaluate(a.root,a.joint,result,a.seed,a.arm)
        else:
            count(a.root,a.native,result)
