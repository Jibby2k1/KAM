"""Opened native text and trained source-prefix counterfactuals."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from joint_source import HISTORY, retune
from ordered_context import Native, MODES
from native_model import Native as Original
from order_train import AGES, BATCH, SEEDS, assess, data, loss_outputs
from native_tape import SPAN, TARGETS, sha, write


def read(path):
    return json.loads(path.read_text())


@torch.inference_mode()
def counterfactual(model, dataset):
    raw, bank, docs = dataset
    result = {}
    for i in range(0,len(raw),BATCH):
        r, b = raw[i:i+BATCH].long(), bank[i:i+BATCH].long()
        y = r[:,-TARGETS:]
        with torch.autocast(r.device.type,dtype=torch.bfloat16,enabled=r.is_cuda):
            lp, neutral = Original.forward(model,r,b)
            v,age,d,before,alpha = neutral
            raw_score,far = model.derived(r,v,age,d)
            perm_score,_ = model.derived(r,v,age,d,sham=True)
            lag_weights = model.pool.lag_weight
            model.pool.lag_weight = lag_weights.flip(0)
            try:
                reversed_score,_ = model.derived(r,v,age,d)
            finally:
                model.pool.lag_weight = lag_weights
            w = retune(before,far,model.memory.source_weight*raw_score)
            alternate = retune(before,far,model.memory.source_weight*perm_score)
            reversed_vote = retune(before,far,model.memory.source_weight*reversed_score)
            c = loss_outputs(lp,y,(v,age,d,w,alpha))[0]
            p = loss_outputs(lp,y,(v,age,d,alternate,alpha))[0]
            b0 = loss_outputs(lp,y,neutral)[0]
            t = torch.arange(SPAN,SPAN+TARGETS,device=r.device)
            eligible = (far & (age<=t[None,:,None]-HISTORY)).sum(-1)>1
            reversed_cost = loss_outputs(lp,y,(v,age,d,reversed_vote,alpha))[0] - c
            changed = (w-before).abs().sum(-1)/2
            values=torch.stack((torch.ones_like(c),p-c,b0-c,changed,eligible.float(),
                 raw_score.masked_fill(~far,0).square().sum(-1),far.sum(-1).float(),reversed_cost),dim=2)
        for g,row in zip(docs[i:i+BATCH].tolist(),values.double().sum(1).cpu().numpy(),strict=True):
            result.setdefault(str(g),np.zeros_like(row))[:] += row
    return {k:v.tolist() for k,v in sorted(result.items())}


def evaluate(native,signed,ext,fresh,root,seed,mode,device):
    lock_path=root/"run"/"QUALIFIED.json"
    lock=read(lock_path)
    assert lock["eval"]==sha(root/"EVAL.sha256")
    info=root/"run"/f"fit-{seed}-{mode}.json"
    assert sha(info)==lock["fit"][info.name]
    fitted=read(info)
    model=Native(mode,seed).to(device)
    weight=root/"run"/f"{seed}-{mode}-{AGES[-1]}.pt"
    assert sha(weight)==fitted["trace"][str(AGES[-1])]["sha256"]
    model.load_state_dict(torch.load(weight,weights_only=True,map_location=device))
    model.eval()
    scores={}
    for title,tape,role in (("wikitext",native/"tape","test"),("wiki",signed/"tape","wiki"),
                           ("gutenberg",ext/"tape","book"),("fedreg",ext/"tape","fr"),
                           ("fresh_book",fresh/"tape","book"),("fresh_fr",fresh/"tape","fr")):
        ds,digest=data(tape,role,device)
        assert digest==lock["tests"][title]
        report=assess(model,ds)
        report["context_counterfactual"]=counterfactual(model,ds)
        scores[title]=report
    write(root/"run"/f"held-{seed}-{mode}.json",dict(seed=seed,mode=mode,fit=sha(info),
          seal=sha(lock_path),scores=scores))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("native","signed","transfer","fresh","root"):
        p.add_argument(key,type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("mode",choices=MODES)
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    evaluate(a.native,a.signed,a.transfer,a.fresh,a.root,a.seed,a.mode,torch.device(a.device))
