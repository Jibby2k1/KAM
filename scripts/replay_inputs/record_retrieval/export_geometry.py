"""Publish a compact visual projection of the generated-data affinity matrices."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np

from report import AGES, KINDS, SEEDS, read


def materialize(root):
    fixed=read(root,f"held-{SEEDS[1]}.safe.json.gz")
    summary=read(root,"summary.safe.json")
    by_kind={}
    for kind in KINDS:
        by_kind[kind]={}
        for label in ("answer","aux"):
            arm=f"{kind}_{label}"
            matrices=[np.asarray(fixed["arms"][arm][age]["geometry"]["affinities"]) for age in AGES]
            assert all(m.shape==(2,24,24) and np.isfinite(m).all() for m in matrices)
            shown=[np.clip(np.rint(100*m),-100,100).astype(int).reshape(2,-1).tolist()
                   for m in matrices]
            by_kind[kind][label]={"maps":shown,
                "address":[summary["trajectory"][arm][age]["score"]["64"]["address_top1"]["mean"]
                           for age in AGES]}
    return {"ages":list(map(int,AGES)),"seed":int(SEEDS[1]),"models":by_kind}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("receipts",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(materialize(a.receipts),sort_keys=True,separators=(",",":"))+"\n")
