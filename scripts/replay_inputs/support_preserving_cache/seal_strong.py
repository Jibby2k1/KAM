"""Check frozen dataset features and controller selections before held scoring."""
import argparse
import json
from pathlib import Path

import numpy as np

from native_tape import sha,write

SEEDS=(942661,942673,942707)
REGIMES=("free","preserve")
MODES=("affine","product","affine_rank","product_rank")
STEPS=(0,32,128,384)


def read(p):
    return json.loads(p.read_text())


def run(features,out):
    fit=features/"fit-features.json"
    held=features/"held-features.json"
    fit_info,held_info=read(fit),read(held)
    assert fit_info["count_tape"]==held_info["count_tape"]
    assert fit_info["base"]==held_info["base"]
    assert not list(out.glob("held-*.json"))
    assert set(fit_info["roles"])=={"fit","cal"}
    assert fit_info["roles"]["fit"]["documents"]==40
    assert fit_info["roles"]["cal"]["documents"]==20
    assert set(held_info["roles"])=={"crec","book"}
    for name,info in {**fit_info["roles"],**held_info["roles"]}.items():
        assert sha(features/f"{name}.npz")==info["sha256"]
        if name in held_info["roles"]:
            assert info["documents"]>=6 and info["targets"]>=6*96*32
    seals={}
    for seed in SEEDS:
        order=set()
        for regime in REGIMES:
            p=out/f"fit-{regime}-{seed}.json"
            model=read(p)
            assert model["seed"]==seed and model["regime"]==regime and model["feature_sha"]==sha(fit)
            assert model["chosen_article_count"]==32 and 0<=model["scalar"]<=.95
            assert set(model["modes"])==set(MODES)
            for mode,info in model["modes"].items():
                trace=info["trace"]
                assert set(trace)==set(map(str,STEPS))
                expected=min(STEPS,key=lambda x:trace[str(x)]["nll"])
                assert expected==info["selected"]
                for age,t in trace.items():
                    assert np.isfinite([t["nll"],t["hit_nll"],t["miss_nll"],*t["beta"],*t["rank"]]).all()
                    assert len(t["rank"])==(5 if mode.endswith("rank") else 0)
                    assert len(t["beta"])==(8 if mode.startswith("product") else 6)
                    if age=="0":
                        assert not any(t["beta"]+t["rank"])
            order.add(model["order_sha"])
            seals[p.name]=sha(p)
        assert len(order)==1
    write(out/"SEAL.json",dict(fit_features=sha(fit),held_features=sha(held),fit=seals,
                                scorer=sha(Path(__file__).with_name("SCORE.sha256"))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("features",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.features,a.out)
