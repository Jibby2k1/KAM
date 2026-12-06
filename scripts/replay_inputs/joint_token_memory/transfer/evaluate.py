"""Score source-disjoint pretraining checkpoints after sealing equal exposures."""
import argparse
from pathlib import Path

import numpy as np
import torch

from complement_model import ARMS,Decoder
from joint_train import AGES,BATCH
from model import Model
from prepare import TARGETS,sha_file
from score_joint import aggregate,signature
from train import SEEDS,inputs,read,vocab_bytes,write


ALL_ARMS=(*ARMS,"short","wide")
ROLES=("book","fr")
FINAL=str(AGES[-1])


def lock(root,prior):
    init=root/"SEALED.json"
    sealed=read(init)
    assert sealed==signature(root,prior)
    protocol=sha_file(root/"transfer"/"PROTOCOL.md")
    tapes=root/"transfer"/"tape"
    bank=root/"transfer"/"bank"
    receipt=read(tapes/"receipt.json")
    assert receipt["tokenizer"]==sha_file(prior/"tokenizer.json")
    assert receipt["roster"]==sha_file(root/"transfer"/"SOURCES.tsv")
    assert read(bank/"receipt.json")["tape"]==sha_file(tapes/"receipt.json")
    files={}
    saved={}
    for seed in SEEDS:
        measure=set()
        for arm in ALL_ARMS:
            store=root/("runs" if arm in ARMS else "dense")
            p=store/f"{seed}-{arm}.json"
            spec=read(p)
            assert spec["seed"]==seed and spec["arm"]==arm
            assert spec["tape"]==sealed["train"] and spec["bank"]==sealed["bank"]
            if arm in ARMS:
                assert sha_file(p)==sealed["fits"][f"{seed}-{arm}"]
            else:
                assert spec["protocol"]==protocol
            measure.add((spec["initial"],spec["exposure_sha256"]))
            v=spec["ages"][FINAL]
            cp=store/f"{seed}-{arm}-{FINAL}.pt"
            assert sha_file(cp)==v["sha256"]
            assert v["exposures"]==AGES[-1]*BATCH*TARGETS
            files[f"{seed}-{arm}"]=sha_file(p)
            saved[f"{seed}-{arm}"]=v["sha256"]
        assert len(measure)==1, (seed,measure)
    return dict(protocol=protocol,previous_seal=sha_file(init),files=files,checkpoints=saved,
        tape=sha_file(tapes/"receipt.json"),bank=sha_file(bank/"receipt.json"),scorer=sha_file(Path(__file__)))


@torch.inference_mode()
def dense_aggregate(net,source,bytes_):
    tokens,banks,hosts=source
    out={}
    for i in range(0,len(tokens),BATCH):
        raw,bank=tokens[i:i+BATCH].long(),banks[i:i+BATCH].long()
        y=raw[:,-TARGETS:]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            lp,_=net(raw,bank)
            loss=-lp.gather(-1,y[...,None]).squeeze(-1)
        z=torch.zeros_like(loss)
        v=torch.stack((torch.ones_like(loss),bytes_[y],loss,loss,loss,z,z,z,z,z,z,z),-1)
        for g,a in zip(hosts[i:i+BATCH],v.double().sum(1).cpu().numpy(),strict=True):
            out.setdefault(str(g),np.zeros_like(a))[:]+=a
    return {k:v.tolist() for k,v in sorted(out.items())}


def score(root,prior,seed,arm,seal):
    gpu=torch.device("cuda")
    arch=Decoder(arm,seed) if arm in ARMS else Model(arm,seed)
    stage="runs" if arm in ARMS else "dense"
    path=root/stage/f"{seed}-{arm}-{FINAL}.pt"
    assert read(seal)["checkpoints"][f"{seed}-{arm}"]==sha_file(path)
    arch.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    arch.to(gpu).eval()
    data={}
    bytes_=vocab_bytes(prior/"tokenizer.json",gpu)
    assess=aggregate if arm in ARMS else dense_aggregate
    for r in ROLES:
        batch=inputs(root/"transfer"/"tape",root/"transfer"/"bank",r,gpu)
        data[r]=assess(arch,batch,bytes_)
    f=root/"transfer"/"scores"
    f.mkdir(exist_ok=True)
    write(f/f"{seed}-{arm}.json",dict(arm=arm,seed=seed,age=int(FINAL),checkpoint=sha_file(path),
           seal=sha_file(seal),roles=data,columns=("targets","bytes","loss","cropped","lexical","cover","novel",
           "novel_loss","novel_lexical","geo_mass","edit_targets","edit_delta")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("mode",choices=("seal","score"))
    p.add_argument("seed",type=int,choices=SEEDS,nargs="?")
    p.add_argument("arm",choices=ALL_ARMS,nargs="?")
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    path=a.root/"transfer"/"SEALED.json"
    locked=lock(a.root,a.prior)
    if a.mode=="seal":
        assert not path.exists()
        write(path,locked)
    else:
        assert read(path)==locked
        score(a.root,a.prior,a.seed,a.arm,path)
