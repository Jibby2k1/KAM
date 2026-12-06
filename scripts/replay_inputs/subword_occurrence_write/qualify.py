"""Judge published support prerequisites before fitting the write heads."""
import argparse
from pathlib import Path

import numpy as np

from occurrence import Counts, DOMAINS, dev_fit, frame, load, predict, weights
from prepare import write


def audit(root):
    counts=Counts(load(root,"count-train"))
    dev=frame(load(root,"dev"),counts)
    fit=dev_fit(dev)
    by_work={}
    for name in DOMAINS:
        f=frame(load(root,name),counts)
        vs=(weights(f["x"]@fit["clause"],f["p"])*f["y"]).sum(axis=-1)
        p=predict(f["b"],vs,f["p"],fit["gamma"])
        oracle=predict(f["b"],f["y"].any(axis=-1),f["p"],fit["gamma"])
        mask=f["ambiguity"]
        by_work[name]={"ordinary_targets":len(vs),"target_available":int(f["y"].any(axis=-1).sum()),
                       "ambiguous_targets":int(mask.sum()),"ambiguous_chapters":len(set(f["group"][mask])),
                       "oracle_gain":float(np.log(oracle/p).mean())}
    passed=all(v["ambiguous_targets"]>=200 and v["ambiguous_chapters"]>=8
               and v["oracle_gain"]>=.05 for v in by_work.values())
    return {"qualified":passed,"works":by_work,"dev_fixed_calibration":fit}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    write(a.root/"qualification.json",audit(a.root))
