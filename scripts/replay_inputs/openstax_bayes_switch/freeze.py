"""Seal previous fit checkpoints and converged gate baselines before fresh scoring."""
import argparse
import json
from pathlib import Path

import numpy as np

from fit import cache_view,cache_probs,features,get,held_counts,train_rows,prior
from optimizer_audit import new_fit
from mixture import fixture

SEEDS=(881431,881449,881461)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    prior_train=get(a.previous,"train")
    dev=get(a.previous,"dev")
    receipt={"switch":{"p01":.04,"p10":.10,"initial":2/7,"heavy_cache_weight":.75},
             "seeds":{},"fixtures":fixture(),
             "previous_input_hashes":{role:prior.stamp(a.previous/f"{role}.npz") for role in ("train","dev")}}
    for seed in SEEDS:
        source=a.previous/f"seed-{seed}/seal.json"
        old=json.loads(source.read_text())
        for role,sha in receipt["previous_input_hashes"].items():
            if sha!=old["source_hashes"][role]:
                raise ValueError("previous fit input mismatch")
        sampled=train_rows(prior_train["windows"],seed)
        count=old["count"]
        probabilities=np.exp(held_counts(sampled,dev["windows"],count["order"],count["alpha_idx"]))
        cache=cache_view(dev,4096)
        m,mass,visible=cache_probs(cache,old["fits"]["count_long"]["parameters"])
        gates={}
        for arm in ("stateless","recurrent"):
            x=features(cache,probabilities,m,mass,visible,arm=="recurrent")
            w,audit=new_fit(x[visible],probabilities[visible],m[visible],old["fits"][arm]["coefficients"])
            if not audit["converged"]:
                raise ValueError("comparison gate unconverged")
            gates[arm]={"coefficients":w.tolist(),"history":audit}
        receipt["seeds"][str(seed)]={"count":old["count"],"train_sample":old["train_sample"],
                                     "old_seal_hash":prior.stamp(source),
                                     "caches":{k:old["fits"][k]["parameters"] for k in ("count_long","count_short")},
                                     "converged_gates":gates}
    prior.write(a.out,receipt)
