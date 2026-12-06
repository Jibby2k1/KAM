"""Historical test scorer and article-level uncertainty for the joint-training pilot."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bridge_train import MODES, SEEDS, file_sha
from count_control import fit_for_seed
from count_model import data, likelihood


def read(path):
    return json.loads(path.read_text())


def count_test(tape,count_fit):
    receipt=tape/"tape.safe.json"
    assert count_fit["tape"]==file_sha(receipt)
    manifest=read(receipt)
    rows=data(tape,"test",manifest)
    group_path=tape/"test-groups.npy"
    assert file_sha(group_path)==manifest["test"]["article_array_sha256"]
    groups=np.load(group_path,allow_pickle=False)
    ids,inv=np.unique(groups,return_inverse=True)
    results={}
    for seed in SEEDS:
        cfg=count_fit["fits"][str(seed)]
        params,order=fit_for_seed(tape,seed)
        assert order==cfg["train_order"]
        chosen=params[0],params[1][:cfg["selected"]]
        loss=list(likelihood(chosen,rows))[-1]
        assert loss.shape==(len(rows),128)
        per_group=np.bincount(inv,weights=loss.sum(1),minlength=len(ids))
        results[str(seed)]=per_group
    return results,128*np.bincount(inv,minlength=len(ids))


def contrast(a,b,counts):
    d=np.stack([b[s]-a[s] for s in SEEDS]).mean(0)
    resamples=np.random.default_rng(560331).integers(len(counts),size=(10000,len(counts)))
    gains=d[resamples].sum(1)/counts[resamples].sum(1)
    return dict(gain=float(d.sum()/counts.sum()),ci95=np.quantile(gains,[.025,.975]).tolist(),
                seedwise={str(s):float((b[s]-a[s]).sum()/counts.sum()) for s in SEEDS})


def run(tape,stage,count_path,out):
    count,counts=count_test(tape,read(count_path))
    count={int(k):v for k,v in count.items()}
    per_model={k:{} for k in MODES}
    removed={k:{} for k in MODES}
    fit_records={}
    for seed in SEEDS:
        test=read(stage/f"test-{seed}.json")
        fit=read(stage/f"fit-{seed}.json")
        assert test["fit_seal"]==file_sha(stage/f"fit-{seed}.json")
        assert test["tape"]==fit["tape"]==file_sha(tape/"tape.safe.json")
        assert fit["order"]==read(count_path)["fits"][str(seed)]["train_order"]
        fit_records[str(seed)]=test["fit_seal"]
        for mode,d in test["mode_scoring"].items():
            sums=np.asarray(d["groups"])
            np.testing.assert_array_equal(sums[:,0],counts)
            per_model[mode][seed]=sums[:,1]
            removed[mode][seed]=sums[:,2]
    modal={**per_model,"count":count}
    pair={f"group_vs_{baseline}":contrast(per_model["group"],modal[baseline],counts)
          for baseline in ("local","fixed","record","count")}
    advances=all(pair[f"group_vs_{k}"]["gain"]>=.001 and pair[f"group_vs_{k}"]["ci95"][0]>0
                 for k in ("local","fixed","record"))
    nll={k:float(np.stack(list(v.values())).mean(0).sum()/counts.sum()) for k,v in modal.items()}
    report=dict(tape=file_sha(tape/"tape.safe.json"),fit_records=fit_records,
                test_documents=int(len(counts)),targets=int(counts.sum()),
                advances=advances,contrasts=pair,mean_nll=nll,
                inference_memory_cost={k:contrast(per_model[k],v,counts) for k,v in removed.items()},
                seed_nll={k:{str(s):float(x.sum()/counts.sum()) for s,x in v.items()} for k,v in modal.items()})
    out.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("tape","stage","count_fit","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.tape,a.stage,a.count_fit,a.out)
