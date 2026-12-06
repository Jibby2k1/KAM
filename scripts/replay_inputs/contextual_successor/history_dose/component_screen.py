"""Opened algebraic screen of present-context and historical-context increments."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from prepare_dose import PANELS
from prepare_fresh import definition
from probe import interval, materialize, numpy_data, outcome, sha, summarize
from score_states import centered


def screen(payload, contextual, work):
    fresh=contextual/"fresh"
    hold=json.loads((fresh/"landmark-receipt.json").read_text())
    fit=json.loads((fresh/"fit-lock.json").read_text())
    locked=json.loads((work/"results.json").read_text())
    tokenizer=payload/"subword-occurrence-write/model/tokenizer.json"
    model=tokenizer.with_name("model.safetensors")
    assert sha(tokenizer)==fit["tokenizer"] and sha(model)==fit["model_weights"]
    tok=Tokenizer.from_file(str(tokenizer))
    emb=load_file(model)["transformer.wte.weight"]
    w=np.asarray(fit["weights"]["context"])
    reports={}
    for name in PANELS:
        src=hold["domains"][name]
        assert all(sha(fresh/"raw"/f)==digest for f,digest in src["raw"].items())
        tape=numpy_data(fresh/f"{name}.npz",src["input_sha256"])
        lp=json.loads((fresh/f"local-{name}.json").read_text())
        probability=np.exp(numpy_data(fresh/f"local-{name}.npz",lp["sha256"])["logp"].astype(np.float64))
        data=materialize(tape,probability,definition(fresh/"raw",tok,name),emb)
        mask=data["mask"]
        receipt=work/f"capture-{name}.json"
        assert sha(receipt)==locked["capture_receipts"][name]
        report=json.loads(receipt.read_text())
        captured=numpy_data(work/f"capture-{name}.npz",report["sha256"])
        prior=json.loads((fresh/f"features-{name}.json").read_text())
        full=numpy_data(fresh/f"features-{name}.npz",prior["sha256"])["keys"].astype(np.float64)
        short=captured["both6"].astype(np.float64)
        q_increment=captured["key6"].astype(np.float64)-short
        k_increment=captured["query6"].astype(np.float64)-short
        crossed=full-short-q_increment-k_increment
        reconstruct=short+q_increment+k_increment+crossed
        np.testing.assert_allclose(full,reconstruct,atol=1e-14,rtol=0)
        recipes={
            "full":full, "short":short, "short_crossed":short+crossed,
            "short_one_sided_mean":short+(q_increment+k_increment)/2,
            "short_two_additive":short+q_increment+k_increment,
            "short_plus_half_crossed":short+(crossed/2),
        }
        scores={}
        ix=np.arange(len(data["row"]))
        for tag, sim in recipes.items():
            z=np.concatenate([data["x"],centered(sim[...,1:],mask)],axis=-1)
            scores[tag]=outcome(w,z,data,ix)
        reports[name]=summarize(data,scores)
        assert reports[name]["arms"]["full"]==locked["panels"][name]["arms"]["full"]
        assert reports[name]["arms"]["short"]==locked["panels"][name]["arms"]["both6"]
    sections={"minutes":[reports["minutes2023"]],"books":[reports["darwin"],reports["mill"]]}
    summary={}
    for name, panels in sections.items():
        n=sum(d["targets"] for d in panels)
        summary[name]={}
        for arm in panels[0]["arms"]:
            diff=sum(x["targets"]*(x["arms"][arm]["gain"]-x["arms"]["full"]["gain"]) for x in panels)/n
            summary[name][arm]={"gain_over_full":diff,"ci95":interval(panels,arm,"full")}
    return dict(status="exploratory, already opened data, original fitted weights",
                source=sha(work/"results.json"), contrasts=summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("payload",type=Path)
    p.add_argument("contextual",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(screen(a.payload,a.contextual,a.work),indent=2,sort_keys=True)+"\n")
