"""Post-hold diagnostic: intervene on the same frozen ranker, with no refit."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from prepare_fresh import definition
from probe import interval, materialize, numpy_data, outcome, sha, summarize
from score_fresh import PANELS
from score_states import arms


def run(parent, fresh):
    index=fresh/"landmark-receipt.json"
    manifest=json.loads(index.read_text())
    lock=fresh/"fit-lock.json"
    fit=json.loads(lock.read_text())
    held=json.loads((fresh/"results.json").read_text())
    assert held["fit_lock"]==sha(lock) and held["manifest"]==sha(index)
    model=parent/"subword-occurrence-write/model"
    assert sha(model/"tokenizer.json")==fit["tokenizer"] and sha(model/"model.safetensors")==fit["model_weights"]
    tok=Tokenizer.from_file(str(model/"tokenizer.json"))
    emb=load_file(model/"model.safetensors")["transformer.wte.weight"]
    w=np.asarray(fit["weights"]["context"])
    panels={}
    for name in PANELS:
        spec=manifest["domains"][name]
        assert all(sha(fresh/"raw"/f)==digest for f,digest in spec["raw"].items())
        d=numpy_data(fresh/f"{name}.npz",spec["input_sha256"])
        cfg=fresh/f"local-{name}.json"
        p=numpy_data(fresh/f"local-{name}.npz",json.loads(cfg.read_text())["sha256"])
        cfg_f=fresh/f"features-{name}.json"
        f=numpy_data(fresh/f"features-{name}.npz",json.loads(cfg_f.read_text())["sha256"])
        assert sha(cfg)==held["capture_receipts"][name]["local"]
        assert sha(cfg_f)==held["capture_receipts"][name]["feature"]
        data=materialize(d,np.exp(p["logp"].astype(np.float64)),definition(fresh/"raw",tok,name),emb)
        matrices,_=arms(data,f)
        features=matrices["context"]
        for idx in range(3):
            key=f"without_layer_{(2,4,6)[idx]}"
            matrices[key]=features.copy()
            matrices[key][...,len(w)-3+idx]=0.
        ix=np.arange(len(data["row"]))
        estimates={"fixed":outcome(np.zeros(len(w)),features,data,ix)}
        for key, x in matrices.items():
            estimates[key]=outcome(w,x,data,ix)
        computed=summarize(data,estimates)
        assert computed["arms"]["context"]==held["panels"][name]["arms"]["context"]
        panels[name]=computed

    contrasts={}
    for tag,names in [("minutes2023",["minutes2023"]),("books",["darwin","mill"])]:
        pair=[panels[n] for n in names]
        n=sum(p["targets"] for p in pair)
        contrasts[tag]={}
        for arm in ("control","permuted","outer_edit","without_layer_2","without_layer_4","without_layer_6"):
            effect=sum(p["targets"]*(p["arms"]["context"]["gain"]-p["arms"][arm]["gain"]) for p in pair)/n
            contrasts[tag][arm]={"gain":effect,"ci95":interval(pair,"context",arm)}
    return {"rule":"use the full-dev context fit for every intervention","locked_result":sha(fresh/"results.json"),
            "contrasts":contrasts,"panels":panels}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prior_root",type=Path)
    cli.add_argument("run",type=Path)
    cli.add_argument("out",type=Path)
    a=cli.parse_args()
    a.out.write_text(json.dumps(run(a.prior_root,a.run),indent=2,sort_keys=True)+"\n")
