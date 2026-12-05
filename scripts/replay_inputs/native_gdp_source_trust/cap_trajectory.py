"""Trace the frozen GDP cap at all five originally saved ages."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from frozen import metrics
from learn import AGES, SEEDS, initialize, inputs
from reference import load


@torch.inference_mode()
def curve(tapes, models):
    groups = [load(tapes,"test",i) for i in range(4)]
    y = np.concatenate([v["labels"][:,0] for v in groups])
    q = np.concatenate([v["q"] for v in groups])
    cpu = torch.device("cpu")
    results = {}
    for age in AGES:
        series = {}
        for seed in SEEDS:
            pieces = {"gru":[],"signed":[],"cap":[],"remove":[]}
            for fold, group in enumerate(groups):
                folder = models / f"{fold}-{seed}"
                receipt = json.loads((folder/"fit.json").read_bytes())
                xx = inputs(group,cpu)
                with np.load(folder/"held.npz", allow_pickle=False) as observed:
                    for arm, key in (("gru_audit","gru"),("signed_audit","signed")):
                        path = folder / f"{arm}-{age}.pt"
                        assert sha256(path.read_bytes()).hexdigest() == receipt["arms"][arm]["ages"][str(age)]
                        reader = initialize(arm,seed,cpu).eval()
                        reader.load_state_dict(torch.load(path,weights_only=True)["model"])
                        base, coefficient, support = reader.parts(*xx)
                        z = reader.combine(base,coefficient,support).numpy()
                        np.testing.assert_array_equal(z, observed[f"{arm}:{age}"])
                        pieces[key].append(z)
                        if key == "signed":
                            pieces["cap"].append(reader.combine(base,coefficient,support.clamp(-.25,.25)).numpy())
                            pieces["remove"].append(reader.combine(base,torch.zeros_like(coefficient),support).numpy())
            for k, v in pieces.items():
                series.setdefault(k,[]).append(np.concatenate(v))
        results[str(age)] = {k: metrics(np.stack(values),y,q) for k, values in series.items()}
    return results


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("tapes","models","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    a.output.write_text(json.dumps(curve(a.tapes,a.models),indent=2,sort_keys=True,allow_nan=False)+"\n")
