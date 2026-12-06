"""Freeze candidate verifier choices and all independently created test tape receipts."""
import argparse
from pathlib import Path

import numpy as np

from native_tape import sha,write
from signed import SEEDS,read
from verifier import MODES,STRENGTH


def seal(features,prior,out):
    paths={c:features/f"{c}-features.json" for c in ("dev","opened","fresh")}
    for key,path in paths.items():
        row=read(path)
        for name,part in row["roles"].items():
            assert sha(features/part.get("path",f"{name}.npz"))==part["file"]
            if key=="fresh":
                assert part["articles"]==8 and part["targets"]==32768
    previous=prior/"run"/"SEAL.json"
    seals={}
    for seed in SEEDS:
        p=out/f"fit-{seed}.json"
        f=read(p)
        assert f["seed"]==seed and f["prior"]==sha(previous) and f["features"]==sha(paths["dev"])
        assert f["articles"]==32 and f["pairs"]>1000 and set(f["controllers"])==set(MODES)
        for i,mode in enumerate(MODES):
            r=f["controllers"][mode]
            assert len(r["coefficients"])==4+2*i and np.isfinite(r["coefficients"]).all()
            assert r["selected"]==STRENGTH[np.argmin(r["cal_nll"])]
        seals[p.name]=sha(p)
    write(out/"SEAL.json",dict(fits=seals,prior=sha(previous),features={k:sha(p) for k,p in paths.items()},
                               score=sha(Path(__file__).with_name("SCORE.sha256"))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("features","prior","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    seal(a.features,a.prior,a.out)
