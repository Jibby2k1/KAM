"""Train a matched cap, signed and direct comparison with an isolated held stage."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data import tape_digest
from train import ResidentialReader, inputs
from learn import AGES, BATCH, serialize, state_hash
from reference import group_weights, load

SEEDS = (97613, 97621, 97629, 97633, 97649)
CONTROLS = ("gru","signed","fixed","adaptive")
CANDIDATES = ("switch60","switch75","switch85","switch95")
ARMS = CONTROLS + CANDIDATES


class SwitchReader(ResidentialReader):
    def __init__(self, arm, threshold):
        super().__init__(arm if arm in CONTROLS else "signed")
        self.threshold = threshold

    def parts(self, *args, intervention=None):
        base, coefficient, support = super().parts(*args)
        if self.threshold is None:
            return base, coefficient, support
        width = args[-1][:,None] / 4.
        limited = support.clamp(-width,width)
        if intervention == "cap":
            return base, coefficient, limited
        if intervention == "bypass":
            return base, coefficient, support
        route = 4 * args[2].abs().amax(1,keepdim=True) >= self.threshold
        return base, coefficient, torch.where(route,limited,support)


def make(arm, seed, threshold):
    torch.manual_seed(seed)
    return SwitchReader(arm,threshold)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fit(tapes, dest, fold, seed):
    d = load(tapes,"train",fold)
    xx = inputs(d)
    y = torch.as_tensor(d["labels"][:,0])
    rng = np.random.default_rng(np.random.SeedSequence((346583,fold,seed)))
    sampled = rng.choice(len(y), size=(AGES[-1],BATCH),p=group_weights(d["q"]))
    dest.mkdir(parents=True,exist_ok=True)
    row = dict(tape=tape_digest(d),fold=fold,seed=seed,exposure=int(sampled.size),
               schedule=sha256(sampled.tobytes()).hexdigest(),arms={})
    cutoffs = json.loads((tapes/"receipt.json").read_bytes())["roles"][f"train-{fold}"]["candidate_cutoffs"]
    for arm in ARMS:
        threshold = cutoffs[arm[6:]] if arm in CANDIDATES else None
        model = make(arm,seed,threshold)
        opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
        actual = sum(p.numel() for p in model.parameters())
        age_sha = {}
        row["arms"][arm] = dict(parameters=actual,initial=state_hash(model),checkpoints=age_sha,threshold=threshold)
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
    assert {x["parameters"] for x in row["arms"].values()} == {1182}
    assert len({x["initial"] for x in row["arms"].values()}) == 1
    serialize(dest/"fit.json",row)


@torch.inference_mode()
def predict(tapes, dest, fold, seed, role, selection):
    test = load(tapes,role,fold)
    x = inputs(test)
    row = json.loads((dest/"fit.json").read_bytes())
    assert (row["fold"],row["seed"]) == (fold,seed)
    fit_sha = digest(dest/"fit.json")
    if role == "test":
        lock = json.loads(selection.read_bytes())
        assert lock["fits"][f"{fold}-{seed}"] == fit_sha
        chosen = lock["selected"]
        arms = (*CONTROLS,chosen)
        ages = AGES
    else:
        arms, ages = CANDIDATES, AGES[-1:]
        chosen = None
    scores = {}
    for arm in arms:
        book = row["arms"][arm]
        model = make(arm,seed,book["threshold"]).eval()
        for age in ages:
            path = dest/f"{arm}-{age}.pt"
            assert digest(path) == book["checkpoints"][str(age)]
            saved = torch.load(path,weights_only=True,map_location="cpu")
            assert saved["age"] == age
            model.load_state_dict(saved["model"])
            logits = model(*x)
            swapped = model(*(col.flip(1) if i not in (3,5) else col for i,col in enumerate(x)))
            torch.testing.assert_close(logits,-swapped,rtol=1e-5,atol=3e-6)
            scores[f"{'gate' if arm==chosen else arm}:{age}"] = logits.numpy()
            if arm == chosen and age == AGES[-1]:
                for action in ("cap","bypass"):
                    scores[f"{action}:{age}"] = model.combine(*model.parts(*x,intervention=action)).numpy()
                scores["routed"] = (4*x[2].abs().amax(1) >= book["threshold"]).numpy()
            if age == 0:
                assert torch.count_nonzero(logits)==0
    np.savez_compressed(dest/f"{role}.npz",**scores)
    serialize(dest/f"{role}.json",dict(tape=tape_digest(test),fit=fit_sha,
                                     predictions=digest(dest/f"{role}.npz")))


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("fit","dev","test"))
    p.add_argument("tapes",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("fold",type=int,choices=range(4))
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("--selection",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    path = a.output/f"{a.fold}-{a.seed}"
    if a.phase == "fit":
        fit(a.tapes,path,a.fold,a.seed)
    else:
        predict(a.tapes,path,a.fold,a.seed,a.phase,a.selection)
