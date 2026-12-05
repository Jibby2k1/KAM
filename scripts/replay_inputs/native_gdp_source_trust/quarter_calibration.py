"""Preserve quarter-resolution confidence and loss for the frozen readout tests."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from data import name as quarter_name
from frozen import metrics, replay


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("tapes","models","frozen","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    info=json.loads(a.frozen.read_bytes())
    outputs, held=replay(a.tapes,a.models,"test")
    quarters={}
    for q in np.unique(held["date"]):
        chosen=held["date"]==q
        rows={}
        for arm, values in outputs.items():
            variants=("full","erased",*info["selected"][arm].values())
            rows[arm]={k:metrics(values[k][:,chosen],held["label"][chosen],held["date"][chosen])
                       for k in variants}
        quarters[quarter_name(int(q))]=rows
    a.output.write_text(json.dumps(quarters,indent=2,sort_keys=True,allow_nan=False)+"\n")
