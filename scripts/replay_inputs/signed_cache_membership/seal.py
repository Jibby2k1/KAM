"""Lock the selected membership fits and input features before held prediction."""
import argparse
from pathlib import Path

import numpy as np

from native_tape import sha,write
from signed import CAPS,MODES,SEEDS,key,read


def run(features,parent,out):
    h=features/"held-features.json"
    held=read(h)
    assert set(held["roles"])=={"wiki-clean","wiki-shift","crec-clean","crec-shift"}
    assert not list(out.glob("held-*.json"))
    for name,meta in held["roles"].items():
        assert meta["targets"]==({"wiki":57344,"crec":32768}[name.split("-")[0]])
        assert meta["documents"]==({"wiki":56,"crec":8}[name.split("-")[0]])
        assert sha(features/f"{name}.npz")==meta["sha256"]
    parent_seal=parent/"run"/"SEAL.json"
    upstream=read(parent_seal)
    fit={}
    for seed in SEEDS:
        p=out/f"fit-{seed}.json"
        r=read(p)
        assert r["seed"]==seed and r["fit_source"]==upstream["fit_features"] and r["prior_seal"]==sha(parent_seal)
        assert r["training_articles"]==32 and len(r["split"])==64
        assert set(r["models"])==set(MODES)
        for mode,v in r["models"].items():
            assert set(v["scales"])=={key(c) for c in CAPS}
            assert all(np.isfinite(row["validation"]).all() for row in v["scales"].values())
            if mode!="isotonic":
                curve=np.asarray(v["model"]["history"])
                assert len(curve)>=2 and np.all(np.diff(curve)<=1e-13)
                assert np.isfinite(v["model"]["weights"]).all()
        fit[p.name]=sha(p)
    write(out/"SEAL.json",dict(fit=fit,prior=sha(parent_seal),features=sha(h),
                                scorer=sha(Path(__file__).with_name("SCORE.sha256"))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("features","prior","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.features,a.prior,a.out)
