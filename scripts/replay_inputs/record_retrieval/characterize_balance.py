"""Reconstruct the frozen address and read from archived field-affinity matrices."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from label_balance import all_panels
from model import ARMS
from panel import digest
from run import parsed

SEEDS=(881431,881449,881461)


def summarize(fit_path):
    data=all_panels()
    panels={name:[x.numpy() for x in parsed(view,torch.device("cpu"))] for name,view in data.items()}
    out={}
    for seed in SEEDS:
        held=json.loads(gzip.decompress((fit_path/f"held-{seed}.safe.json.gz").read_bytes()))
        receipt=json.loads((fit_path/f"balance-{seed}.safe.json").read_text())
        assert receipt["panel_hashes"]=={name:digest(v) for name,v in data.items()}
        out[seed]={}
        for arm in ARMS:
            matrix=np.asarray(held["arms"][arm]["4096"]["geometry"]["affinities"])
            read=receipt["arms"][arm]["4096"]
            response=np.asarray(read["forced_payload_margins"])
            metrics={}
            for part,(keys,query,value,label,gold,sham) in panels.items():
                x=matrix[0,query[:,0,None],keys[:,:,0]]
                y=matrix[1,query[:,1,None],keys[:,:,1]]
                score=4*(x+y+(x*y if arm.startswith("product") else 0))
                probs=np.exp(score-score.max(1,keepdims=True))
                probs/=probs.sum(1,keepdims=True)
                logits=(probs*response[value]).sum(-1)
                ok=((logits>0)==label).reshape(-1,2).all(1)
                observed=read["eval"][part]
                stable=(np.abs(logits).reshape(-1,2)>2e-5).all(1)
                assert abs(ok.mean()-observed["both_correct"])<=1-stable.mean()+1e-12
                types=(keys[:,:,0]==query[:,0,None]).astype(int)+2*(keys[:,:,1]==query[:,1,None])
                per_type=(probs[:,:,None]*(types[:,:,None]==np.arange(4))).sum(1).mean(0)
                assert abs(per_type[3]-observed["gold_mass"])<2e-6
                check={"reconstructed_both":float(ok.mean()),"route_mass":per_type.tolist()}
                if part=="balanced":
                    relative=((types != 3)&(value==label[:,None])).argmax(1)
                    group=types[np.arange(len(types)),relative].reshape(-1,2)[:,0]
                    check["by_same_label_distractor"]={
                        str(i):{"pairs":int((group==i).sum()),"both":float(ok[group==i].mean())}
                        for i in range(3)}
                metrics[part]=check
            out[seed][arm]={"forced_payload_margins":response.tolist(),"score":metrics}
    return {"route_categories":["neither field","first field only","second field only","both fields"],
            "seeds":out}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("receipts",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    value=summarize(a.receipts)
    print(json.dumps(value,sort_keys=True,allow_nan=False))
