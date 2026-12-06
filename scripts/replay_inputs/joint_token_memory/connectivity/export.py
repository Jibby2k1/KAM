"""Export component profiles for the course threshold explorer."""
import argparse
import json
from pathlib import Path

import numpy as np

from plot_connectivity import STEPS,check


def export(receipts):
    rows=check(receipts)
    profiles={}
    for arm,sample in rows.items():
        profiles[arm]={step:{kind:np.round(np.mean([r["ages"][step][kind]["full"]["profile"] for r in sample],axis=0),5).tolist()
                             for kind in ("query","key")}
                       for step in STEPS}
    return dict(thresholds=rows["dot"][0]["thresholds"],profiles=profiles)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("receipts",type=Path)
    parser.add_argument("out",type=Path)
    a=parser.parse_args()
    a.out.write_text(json.dumps(export(a.receipts),allow_nan=False,separators=(",",":"))+"\n")
