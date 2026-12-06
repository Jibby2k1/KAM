"""Evaluate the registered three-seed score vectors without fitting."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from prepare_transfer import DOMAINS, new_docs
from probe import materialize, numpy_data, outcome, sha, summarize
import probe
import score_states
from score_states import centered
from train_regimes import MODELS, SEEDS, STEPS, VIEWS, effect, prediction


def run(base, context, regime, work):
    fit=work/"fit-lock.json"
    lock=json.loads(fit.read_text())
    protocol=sha(work/"PROTOCOL.md")
    trained=regime/"fit-lock.json"
    assert lock["scoring_fit"]==sha(trained) and lock["score"]==sha(Path(__file__))
    assert lock["protocol"]==protocol and lock["roster"]==sha(work/"roster.json")
    assert lock["feature_code"]==sha(Path(score_states.__file__)) and lock["read_code"]==sha(Path(probe.__file__))
    assert lock["training_code"]==sha(regime/"train_regimes.py")
    receipt=work/"landmark-receipt.json"
    source=json.loads(receipt.read_text())
    assert source["fit_lock"]==sha(fit) and source["protocol"]==protocol
    history=json.loads(trained.read_text())
    assert history["code"]==lock["training_code"]
    model=base/"subword-occurrence-write/model"
    assert sha(model/"tokenizer.json")==lock["tokenizer"] and sha(model/"model.safetensors")==lock["model_weights"]
    tok=Tokenizer.from_file(str(model/"tokenizer.json"))
    embed=load_file(model/"model.safetensors")["transformer.wte.weight"]
    roster=json.loads((work/"roster.json").read_text())
    scores, captures={k:{} for k in SEEDS},{}
    for panel in DOMAINS:
        d=source["domains"][panel]
        assert all(sha(work/"raw"/n)==h for n,h in d["raw"].items())
        data=numpy_data(work/f"{panel}.npz",d["input_sha256"])
        lpath,cpath=work/f"local-{panel}.json",work/f"capture-{panel}.json"
        l,c=(json.loads(p.read_text()) for p in (lpath,cpath))
        assert l["fit_lock"]==sha(fit) and l["tape"]==d["input_sha256"]
        assert c["lock"]==sha(work/"LOCK.json") and c["input"]==d["sha256"]
        assert c["capture"]==lock["context_capture"]
        logp=numpy_data(work/f"local-{panel}.npz",l["sha256"])["logp"]
        mat=materialize(data,np.exp(logp.astype(np.float64)),new_docs(work/"raw",tok,roster,panel),embed)
        cos=numpy_data(work/f"capture-{panel}.npz",c["sha256"])
        for a,b in (("row","row"),("step","step"),("mask","mask")):
            np.testing.assert_array_equal(cos[a],mat[b])
        full,short=(cos[k].astype(np.float64) for k in ("full","both6"))
        cross=full+short-cos["key6"].astype(np.float64)-cos["query6"].astype(np.float64)
        features={"full":full,"short":short,"product":cross}
        mat["matrices"]={k:np.concatenate([mat["x"],centered(v[...,1:],mat["mask"])],axis=-1)
                         for k,v in features.items()}
        mat["matrices"]["lexical"]=np.concatenate([mat["x"],np.zeros_like(full[...,1:])],axis=-1)
        ix=np.arange(len(mat["row"]))
        for seed in SEEDS:
            h=history["seeds"][str(seed)]["all"]
            estimate={f"{k}_{v}":prediction(mat,ix,h,STEPS[-1],k,v) for k in MODELS for v in VIEWS}
            for k,v in (("full","full"),("short","short")):
                estimate[f"{k}_{v}_sham"]=prediction(mat,ix,h,STEPS[-1],k,v,True)
            estimate["fixed"]=outcome(np.zeros(10),mat["matrices"]["lexical"],mat,ix)
            scores[seed][panel]=summarize(mat,estimate)
        captures[panel]={"context":sha(cpath),"local":sha(lpath)}
    refs=(
        ("full_over_lexical","full_full","lexical_full"),("full_over_sham","full_full","full_full_sham"),
        ("short_over_lexical","short_short","lexical_short"),("short_over_full","short_short","full_full"),
        ("stable_full_over_lexical","stable_full","lexical_full"),("stable_short_over_lexical","stable_short","lexical_short"),
        ("full_over_fixed","full_full","fixed"),("product_over_lexical","product_full","lexical_full"),
    )
    cohorts={"ecb":["ecb"],"books":["dubois","keller"]}
    deltas={k:{name:effect(scores,labels,(target,),(reference,)) for name,target,reference in refs}
            for k,labels in cohorts.items()}
    verdict={}
    for key,v in deltas.items():
        positive=v["full_over_lexical"]
        verdict[key]=dict(practical=positive["gain"]>=.00025,lower=positive["ci95"][0]>0.,
                          all_seeds=min(positive["by_seed"])>0. and min(v["full_over_sham"]["by_seed"])>0.)
    return dict(decision={k:all(v.values()) for k,v in verdict.items()},criteria=verdict,contrasts=deltas,
                panels=scores,fit_lock=sha(fit),source_receipt=sha(receipt),captures=captures)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("context",type=Path)
    p.add_argument("regime",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.base,a.context,a.regime,a.work),indent=2,sort_keys=True)+"\n")
