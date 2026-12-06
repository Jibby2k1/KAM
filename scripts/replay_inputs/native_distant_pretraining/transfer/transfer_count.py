"""Transfer the unchanged dev-selected byte count reference."""
import argparse
import json
from pathlib import Path

import numpy as np

from native_count import raw, train, losses
from native_tape import sha,write


def run(transfer, original, out):
    selection=original/"run"/"count-fit.json"
    frozen=json.loads(selection.read_text())
    tape=original/"tape"
    receipt=json.loads((transfer/"receipt.json").read_text())
    assert receipt["original"]==frozen["tape"]==sha(tape/"receipt.json")
    model=train(raw(tape,"train")[0])
    for role in ("crec","book"):
        x,groups=raw(transfer,role)
        by_byte=list(losses(model,x,frozen["strength"],frozen["order"]))[-1]
        stats={}
        for k in np.unique(groups):
            part=by_byte[groups==k]
            stats[str(int(k))]=[int(part.size),float(part.sum())]
        write(out/f"count-{role}.json",dict(tape=sha(transfer/"receipt.json"),selection=sha(selection),groups=stats,
                                          mean=float(by_byte.mean()),order=frozen["order"],strength=frozen["strength"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("transfer",type=Path)
    p.add_argument("original",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    run(a.transfer,a.original,a.output)
