"""Reuse the fitted model and score coincident held targets by publisher."""
import argparse
import json
from pathlib import Path

import torch

from native_model import Native
from native_tape import sha,write
from native_train import SEEDS,MODES,AGES,data,assess


def run(tape, original, out, index):
    mode,seed=MODES[index//3],SEEDS[index%3]
    source=json.loads((tape/"receipt.json").read_text())
    directory=original/"run"
    qual=directory/"QUALIFIED.json"
    seal=json.loads(qual.read_text())
    assert seal["tape"]==source["original"]==sha(original/"tape"/"receipt.json")
    fit=directory/f"fit-{seed}-{mode}.json"
    assert seal["fit"][fit.name]==sha(fit)
    checkpoint=directory/f"{seed}-{mode}-{AGES[-1]}.pt"
    assert sha(checkpoint)==json.loads(fit.read_text())["trace"][str(AGES[-1])]["sha256"]
    net=Native(mode,seed).cuda()
    net.load_state_dict(torch.load(checkpoint,weights_only=True,map_location="cuda"))
    for role in ("book","crec"):
        ds,tape_sha=data(tape,role,torch.device("cuda"))
        result=assess(net,ds)
        write(out/f"{role}-{seed}-{mode}.json",dict(seed=seed,mode=mode,fit=sha(fit),tape=tape_sha,
              qualification=sha(qual),held=result))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("transfer",type=Path)
    p.add_argument("original",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("array_index",type=int,choices=range(18))
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    run(a.transfer,a.original,a.output,a.array_index)
