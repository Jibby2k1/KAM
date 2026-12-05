"""Post hoc frozen date-dose and label-aware routing diagnostics."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from native import logprobs, losses, model_for

SEEDS=(881431,881449,881461)


def compare(base,after,article,scope):
    ids=np.unique(article,return_inverse=True)[1]
    count=np.bincount(ids[scope],minlength=ids.max()+1)
    delta=(base-after)[:,scope]
    score=np.bincount(ids[scope],weights=delta.mean(axis=0),minlength=len(count))
    rng=np.random.default_rng(7419)
    sel=rng.integers(0,len(count),size=(4000,len(count)))
    stats=score[sel].sum(axis=1)/count[sel].sum(axis=1)
    return {"gain":float(delta.mean()),"seed_gains":delta.mean(axis=1).tolist(),
            "ci95":np.quantile(stats,[.025,.975]).tolist()}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args()
    tape=dict(np.load(a.root/"test-tape.npz"))
    modes=("no_boost","boost_log2","boost_log4","sham_log2","negative_log2","oracle_direction")
    store={m:[] for m in modes}
    for seed in SEEDS:
        folder=a.root/f"seed-{seed}"
        seal=json.loads((folder/"seal.json").read_text())
        model=model_for(seed,torch.device("cpu"))
        model.load_state_dict(torch.load(folder/"512.pt",weights_only=True,map_location="cpu"))
        logp=logprobs(model,tape["windows"],torch.device("cpu"))
        fitted=seal["arm"]["dated"]["parameters"]
        one={}
        for name,dose in (("no_boost",0),("boost_log2",np.log(2)),("boost_log4",np.log(4)),
                          ("sham_log2",np.log(2)),("negative_log2",-np.log(2))):
            params=[fitted[0],fitted[1],dose,fitted[3]]
            one[name]=losses(logp,tape,params,"dated_sham" if name=="sham_log2" else "dated")[0]
        one["oracle_direction"]=np.minimum.reduce([one[n] for n in ("no_boost","boost_log2","negative_log2")])
        for mode,values in one.items():
            store[mode].append(values)
    data={m:np.array(xs) for m,xs in store.items()}
    article=np.repeat(tape["article"],128)
    result={}
    for name,scope in (("all",np.ones(len(article),bool)),("active",tape["active"]),("conflict",tape["conflict"])):
        result[name]={m:compare(data["no_boost"],data[m],article,scope)
                      for m in modes if m!="no_boost"}
        result[name]["sham_vs_real_boost"]=compare(data["sham_log2"],data["boost_log2"],article,scope)
    a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
