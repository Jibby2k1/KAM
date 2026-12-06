"""Score all context edits using one locked parameter vector."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from prepare_dose import ARMS, PANELS
from prepare_fresh import definition
from probe import interval, materialize, numpy_data, outcome, sha, summarize
import probe
import score_states
from score_states import centered


def paired(panels, coefficients):
    rng=np.random.default_rng(873643)
    value, count = 0., 0
    sums, totals = np.zeros(10000), np.zeros(10000,dtype=np.int64)
    for p in panels:
        records=p["arms"]
        groups=sorted(records["full"]["groups"])
        n=np.array([records["full"]["groups"][g][0] for g in groups])
        delta=np.array([sum(c*records[name]["groups"][g][1] for name,c in coefficients.items())
                        for g in groups])
        ids=rng.integers(len(groups),size=(len(sums),len(groups)))
        value+=delta.sum()
        count+=n.sum()
        sums+=delta[ids].sum(-1)
        totals+=n[ids].sum(-1)
    return {"gain":float(value/count),"ci95":np.quantile(sums/totals,[.025,.975]).tolist()}


def run(payload, companion, work):
    fresh=companion/"fresh"
    lock=json.loads((work/"LOCK.json").read_text())
    inp=json.loads((work/"input-receipt.json").read_text())
    fit=json.loads((fresh/"fit-lock.json").read_text())
    old=json.loads((fresh/"results.json").read_text())
    m=json.loads((fresh/"landmark-receipt.json").read_text())
    assert lock["protocol"]==sha(work/"PROTOCOL.md") and inp["lock"]==sha(work/"LOCK.json")
    assert lock["fit_lock"]==sha(fresh/"fit-lock.json") and lock["fresh_results"]==sha(fresh/"results.json")
    assert lock["fresh_landmarks"]==sha(fresh/"landmark-receipt.json")
    assert sha(Path(probe.__file__))==lock["read_code"] and sha(Path(score_states.__file__))==lock["score_code"]
    model=payload/"subword-occurrence-write/model"
    assert sha(model/"tokenizer.json")==fit["tokenizer"] and sha(model/"model.safetensors")==fit["model_weights"]
    tok=Tokenizer.from_file(str(model/"tokenizer.json"))
    emb=load_file(model/"model.safetensors")["transformer.wte.weight"]
    weights=np.asarray(fit["weights"]["context"])
    reports, geometry, parity, receipts = {}, {}, {}, {}
    for name in PANELS:
        spec=m["domains"][name]
        assert all(sha(fresh/"raw"/f)==digest for f,digest in spec["raw"].items())
        tape=numpy_data(fresh/f"{name}.npz",spec["input_sha256"])
        local_path=fresh/f"local-{name}.json"
        assert sha(local_path)==old["capture_receipts"][name]["local"]
        local_meta=json.loads(local_path.read_text())
        local=np.exp(numpy_data(fresh/f"local-{name}.npz",local_meta["sha256"])["logp"].astype(np.float64))
        data=materialize(tape,local,definition(fresh/"raw",tok,name),emb)
        mask=data["mask"]
        cp=work/f"capture-{name}.json"
        rec=json.loads(cp.read_text())
        assert rec["capture"]==lock["capture"] and rec["input"]==inp["domains"][name]["sha256"]
        assert rec["lock"]==sha(work/"LOCK.json")
        capture=numpy_data(work/f"capture-{name}.npz",rec["sha256"])
        receipts[name]=sha(cp)
        for k,state in (("row",data["row"]),("step",data["step"]),("mask",mask),("layers",np.asarray([0,2,4,6]))):
            np.testing.assert_array_equal(capture[k],state)
        op=fresh/f"features-{name}.json"
        assert sha(op)==old["capture_receipts"][name]["feature"]
        original=numpy_data(fresh/f"features-{name}.npz",json.loads(op.read_text())["sha256"])
        parity[name]={k:float(np.max(np.abs(capture[k]-original[v]))) for k,v in (("full","keys"),("within","sham"))}
        assert max(parity[name].values())<2e-5,parity[name]
        # The independent recapture above verifies fidelity. Use the established full and
        # sham arrays as the anchors to keep their scores exactly reproducible.
        capture["full"]=original["keys"]
        capture["within"]=original["sham"]
        ix=np.arange(len(data["row"]))
        y={"fixed":outcome(np.zeros(len(weights)),np.concatenate([data["x"],np.zeros((*mask.shape,3))],axis=-1),data,ix)}
        stats={}
        for tag in ARMS:
            raw=capture[tag].astype(np.float64)
            matrices=np.concatenate([data["x"],centered(raw[...,1:],mask)],axis=-1)
            y[tag]=outcome(weights,matrices,data,ix)
            delta=raw-capture["full"]
            stats[tag]={"median_abs_cosine_delta":np.median(np.abs(delta[mask]),axis=0).tolist(),
                        "mean_centered_feature_abs":np.mean(np.abs(matrices[...,-3:][mask]),axis=0).tolist()}
        cosine_interaction=(capture["full"].astype(np.float64)-capture["query6"]
                            -capture["key6"]+capture["both6"])
        stats["cosine_interaction"]={
            "median_abs":np.median(np.abs(cosine_interaction[mask]),axis=0).tolist(),
            "mean":np.mean(cosine_interaction[mask],axis=0).tolist(),
        }
        # The recomputed full score must be identical to the already released inference.
        report=summarize(data,y)
        assert report["arms"]["full"]==old["panels"][name]["arms"]["context"]
        reports[name]=report
        geometry[name]=stats
    panels={"minutes2023":[reports["minutes2023"]],"books":[reports["darwin"],reports["mill"]]}
    aggregate={}
    for name,ds in panels.items():
        effects={tag:interval(ds,"full",tag) for tag in ARMS if tag!="full"}
        n=sum(d["targets"] for d in ds)
        by={tag:{"gain":sum(d["targets"]*(d["arms"]["full"]["gain"]-d["arms"][tag]["gain"]) for d in ds)/n,
                 "ci95":ci} for tag,ci in effects.items()}
        interaction=paired(ds,{"query6":1.,"key6":1.,"both6":-1.,"full":-1.})
        rule={"practical_cost":by["key6"]["gain"]>=.00025,
              "positive_lower":by["key6"]["ci95"][0]>0.,
              "equivalent":by["key6"]["ci95"][0]>=-.00025 and by["key6"]["ci95"][1]<=.00025}
        aggregate[name]={"costs":by,"query_key_interaction":interaction,"key6_decision":rule}
    return dict(panels=reports,aggregate=aggregate,geometry=geometry,
                parity=parity,capture_receipts=receipts,lock=sha(work/"LOCK.json"))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("payload",type=Path)
    cli.add_argument("companion",type=Path)
    cli.add_argument("work",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    args.output.write_text(json.dumps(run(args.payload,args.companion,args.work),indent=2,sort_keys=True)+"\n")
