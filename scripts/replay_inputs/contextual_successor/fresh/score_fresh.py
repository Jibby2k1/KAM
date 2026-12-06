"""Score the registered transfer panels without fitting or selecting any parameters."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from prepare_fresh import definition
from probe import interval, materialize, numpy_data, outcome, sha, summarize
from score_states import ARMS, arms

PANELS=("minutes2023","darwin","mill")


def compute(parent, fresh):
    index=fresh/"landmark-receipt.json"
    manifest=json.loads(index.read_text())
    lock=fresh/"fit-lock.json"
    fit=json.loads(lock.read_text())
    if manifest["fit_lock"]!=sha(lock) or fit["scorer"]!=sha(Path(__file__)):
        raise ValueError("fresh score no longer matches the registered transfer protocol")
    if fit["protocol"]!=sha(fresh/"PROTOCOL.md") or fit["preparation"]!=manifest["prepare_code"]:
        raise ValueError("fresh data preprocessing no longer matches the protocol")
    from probe import __file__ as opened_code
    from score_states import __file__ as state_code
    assert sha(Path(opened_code))==fit["read_code"] and sha(Path(state_code))==fit["feature_code"]
    model=parent/"subword-occurrence-write/model"
    assert sha(model/"tokenizer.json")==fit["tokenizer"] and sha(model/"model.safetensors")==fit["model_weights"]
    tokenizer=Tokenizer.from_file(str(model/"tokenizer.json"))
    embeddings=load_file(model/"model.safetensors")["transformer.wte.weight"]
    panels,geometry,receipts={},{},{}
    for name in PANELS:
        spec=manifest["domains"][name]
        source=fresh/"raw"
        if any(sha(source/path)!=digest for path,digest in spec["raw"].items()):
            raise ValueError("source snapshot changed")
        candidate=numpy_data(fresh/f"{name}.npz",spec["input_sha256"])
        local_path=fresh/f"local-{name}.json"
        local=json.loads(local_path.read_text())
        assert local["fit_lock"]==sha(lock) and local["tape"]==spec["input_sha256"]
        prob=np.exp(numpy_data(fresh/f"local-{name}.npz",local["sha256"])["logp"].astype(np.float64))
        path=fresh/f"features-{name}.json"
        feature=json.loads(path.read_text())
        assert feature["domain"]==name and feature["code_sha256"]==fit["state_code"]
        assert feature["input_sha256"]==spec["sha256"] and feature["model"]["model.safetensors"]==fit["model_weights"]
        arrays=numpy_data(fresh/f"features-{name}.npz",feature["sha256"])
        receipts[name]={"feature":sha(path),"local":sha(local_path)}
        data=materialize(candidate,prob,definition(source,tokenizer,name),embeddings)
        matrices,geometry[name]=arms(data,arrays)
        ix=np.arange(len(data["row"]))
        estimates={"fixed":outcome(np.zeros(data["x"].shape[-1]),data["x"],data,ix)}
        for arm in ARMS:
            w=np.asarray(fit["weights"][arm])
            estimates[arm]=outcome(w,matrices[arm],data,ix)
        panels[name]=summarize(data,estimates)
    contrasts={}
    for tag, names in [("minutes2023",["minutes2023"]),("books",["darwin","mill"])]:
        panel=[panels[key] for key in names]
        n=sum(p["targets"] for p in panel)
        contrasts[tag]={}
        for arm, baseline in [("context",k) for k in ("fixed","control","permuted","outer_edit")] + [("control","fixed")]:
            gain=sum(p["targets"]*(p["arms"][arm]["gain"]-p["arms"][baseline]["gain"]) for p in panel)/n
            contrasts[tag][f"{arm}_over_{baseline}"]={"gain":gain,"ci95":interval(panel,arm,baseline)}
    criteria={panel:{"practical_gain":d["context_over_control"]["gain"]>=.00025,
                    "lower_bound_positive":d["context_over_control"]["ci95"][0]>0,
                    "over_shams":all(d[f"context_over_{k}"]["gain"]>0 for k in ("permuted","outer_edit"))}
              for panel,d in contrasts.items()}
    return dict(advance=all(all(c.values()) for c in criteria.values()),criteria=criteria,
                contrasts=contrasts,panels=panels,geometry=geometry,fit_lock=sha(lock),
                manifest=sha(index),capture_receipts=receipts)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prior_root",type=Path)
    cli.add_argument("run",type=Path)
    cli.add_argument("output",type=Path)
    a=cli.parse_args()
    a.output.write_text(json.dumps(compute(a.prior_root,a.run),indent=2,sort_keys=True)+"\n")
