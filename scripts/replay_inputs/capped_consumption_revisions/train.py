"""Train a matched cap, signed and direct comparison with an isolated held stage."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data import tape_digest
from learn import AGES, BATCH, Reader, inputs, serialize, state_hash
from reference import group_weights, load

SEEDS = (93911, 93913, 93923, 93937, 93949)
ARMS = ("gru","signed","capped")


class ConsumptionReader(Reader):
    def __init__(self, arm):
        super().__init__(signed=arm != "gru", blind=False)
        self.capped = arm == "capped"

    def parts(self, *args):
        base, coefficient, support = super().parts(*args)
        return base, coefficient, support.clamp(-.25, .25) if self.capped else support


def make(arm, seed):
    torch.manual_seed(seed)
    return ConsumptionReader(arm)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fit(tapes, dest, fold, seed):
    d = load(tapes,"train",fold)
    xx = inputs(d,"cpu")
    y = torch.as_tensor(d["labels"][:,0])
    rng = np.random.default_rng(np.random.SeedSequence((923531,fold,seed)))
    sampled = rng.choice(len(y), size=(AGES[-1],BATCH),p=group_weights(d["q"]))
    dest.mkdir(parents=True,exist_ok=True)
    row = dict(tape=tape_digest(d),fold=fold,seed=seed,exposure=int(sampled.size),
               schedule=sha256(sampled.tobytes()).hexdigest(),arms={})
    for arm in ARMS:
        model = make(arm,seed)
        opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
        actual = sum(p.numel() for p in model.parameters())
        age_sha = {}
        row["arms"][arm] = dict(parameters=actual,initial=state_hash(model),checkpoints=age_sha)
        for age in range(AGES[-1]+1):
            if age in AGES:
                path = dest/f"{arm}-{age}.pt"
                torch.save(dict(model=model.state_dict(),age=age),path)
                age_sha[age] = digest(path)
            if age == AGES[-1]:
                break
            ids = sampled[age]
            logits = model(*(col[ids] for col in xx))
            objective = nn.functional.binary_cross_entropy_with_logits(logits,y[ids])
            opt.zero_grad(set_to_none=True)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1)
            opt.step()
    assert {x["parameters"] for x in row["arms"].values()} == {1150}
    assert len({x["initial"] for x in row["arms"].values()}) == 1
    serialize(dest/"fit.json",row)


@torch.inference_mode()
def held(tapes, dest, fold, seed):
    test = load(tapes,"test",fold)
    x = inputs(test,"cpu")
    row = json.loads((dest/"fit.json").read_bytes())
    assert (row["fold"],row["seed"]) == (fold,seed)
    scores = {}
    for arm in ARMS:
        model = make(arm,seed).eval()
        for age in AGES:
            path = dest/f"{arm}-{age}.pt"
            assert digest(path) == row["arms"][arm]["checkpoints"][str(age)]
            saved = torch.load(path,weights_only=True,map_location="cpu")
            assert saved["age"] == age
            model.load_state_dict(saved["model"])
            p = model(*x)
            swapped = model(*(col.flip(1) if i != 3 else col for i,col in enumerate(x)))
            torch.testing.assert_close(p,-swapped,rtol=1e-5,atol=2e-6)
            scores[f"{arm}:{age}"] = p.numpy()
            if age == 0:
                assert torch.count_nonzero(p)==0
    np.savez_compressed(dest/"held.npz",**scores)
    serialize(dest/"held.json",dict(tape=tape_digest(test),fit=digest(dest/"fit.json"),
                                   predictions=digest(dest/"held.npz")))


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("fit","held"))
    p.add_argument("tapes",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("fold",type=int,choices=range(4))
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.set_num_threads(1)
    fn = fit if a.phase == "fit" else held
    fn(a.tapes,a.output/f"{a.fold}-{a.seed}",a.fold,a.seed)
