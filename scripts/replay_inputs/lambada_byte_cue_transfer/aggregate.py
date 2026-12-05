"""Bootstrap only count and paired likelihood summaries from sealed private scores."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

SEEDS = (741211, 741223, 741239)
ARMS = ("dot", "kam_identity", "kam_silu", "gru")
AGES = (32, 128, 512, 1024)


def summary(by_seed, samples):
    group = by_seed.mean(0)
    assert np.isfinite(by_seed).all() and by_seed.shape[0] == len(SEEDS)
    reps = group[samples].mean(-1)
    return {"mean": float(group.mean()), "seeds": by_seed.mean(1).tolist(),
            "group_bootstrap_95": np.quantile(reps,[.025,.975]).tolist()}


def metrics(data):
    diffs = {key:x[...,0]-x[...,1] for key,x in data.items()}
    def correct(x):
        return (x>0).astype(float) + .5*(x==0)
    clean, local, cue, sham = (diffs[key] for key in ("clean","local","cue","sham"))
    return {
        "clean_accuracy": correct(clean),
        "local_accuracy": correct(local),
        "clean_minus_local": correct(clean)-correct(local),
        "cue_margin_drop_over_sham": sham-cue,
        "clean_minus_sham_margin": clean-sham,
        "target_sham_minus_cue_logp": data["sham"][...,0]-data["cue"][...,0],
        "other_cue_minus_sham_logp": data["cue"][...,1]-data["sham"][...,1],
        "clean_target_word_nll": -data["clean"][...,0],
        **({"gate_cue_effect_change": (sham-cue)-(diffs["gate_sham"]-diffs["gate_cue"]),
            "gate_clean_target_nll_increase": data["clean"][...,0]-data["gate_clean"][...,0]}
           if "gate_clean" in data else {}),
    }


def process(raw, distances):
    rng=np.random.default_rng(749213)
    n=len(distances)
    index=rng.integers(0,n,size=(8192,n))
    bands={"32_63":(distances<64), "64_plus":(distances>=64)}
    initial={}
    endpoints={}
    for arm in ARMS:
        initial[arm]={}
        for age in AGES:
            views=("clean","local","cue","sham")
            if age==1024 and arm.startswith("kam"):
                views+=("gate_clean","gate_cue","gate_sham")
            values={view:np.stack([r[f"{arm}:{age}:{view}"] for r in raw]) for view in views}
            assert all(x.shape==(len(SEEDS),n,2) for x in values.values())
            initial[arm][age] = metrics(values)
            if age==1024:
                end=initial[arm][age]
                estimates={key:summary(value,index) for key,value in end.items()}
                endpoints[arm]={"measures": estimates,
                                "bands_cue_drop": {band:{"count":int(mask.sum()),
                                                        "mean":float(end["cue_margin_drop_over_sham"][:,mask].mean())}
                                                   for band,mask in bands.items() if any(mask)}}
                ac=estimates["clean_accuracy"]
                gain=estimates["clean_minus_local"]
                effect=estimates["cue_margin_drop_over_sham"]
                endpoints[arm]["native_competence"] = ac["group_bootstrap_95"][0] > .5 and gain["group_bootstrap_95"][0] > 0
                endpoints[arm]["cue_interval_and_seed_gate"] = (
                    effect["group_bootstrap_95"][0] > 0 and sum(value>0 for value in effect["seeds"])>=2)
    ages={arm:{age:{key:summary(value,index) for key,value in d.items()}
               for age,d in matrix.items()} for arm,matrix in initial.items()}
    effect={age:summary(initial["kam_silu"][age]["cue_margin_drop_over_sham"]-
                        initial["kam_identity"][age]["cue_margin_drop_over_sham"],index) for age in AGES}
    loss={age:summary(initial["kam_silu"][age]["clean_target_word_nll"]-
                      initial["kam_identity"][age]["clean_target_word_nll"],index) for age in AGES}
    return {"trajectory":ages,"endpoints":endpoints,"silu_minus_identity_cue":effect,
            "silu_minus_identity_native_word_nll":loss,
            "uncertainty":{"resamples":8192,"seed":749213,"unit":"unique normalized source group",
                           "fit_seeds_conditioned":list(SEEDS)}}


def run(stage):
    source=json.loads((stage/"source.safe.json").read_text())
    rows=json.loads((stage/"private-wire.json").read_text())
    paths=[stage/f"private-{seed}.npz" for seed in SEEDS]
    archives=[np.load(p,allow_pickle=False) for p in paths]
    try:
        assert all(a["wire_sha256"].item()==source["wire_sha256"] for a in archives)
        assert source["minimum_cohort_passed"] and len(rows)==source["eligible_rows"]
        result=process(archives,np.array([r["distance"] for r in rows]))
        result["source"]=source
        out=stage/"aggregate.safe.json"
        with out.open("x") as f:
            json.dump(result,f,allow_nan=False,sort_keys=True)
            f.write("\n")
    finally:
        for a in archives:
            a.close()


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",type=Path)
    a=p.parse_args()
    run(a.stage)
