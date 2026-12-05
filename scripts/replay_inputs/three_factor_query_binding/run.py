"""Fit and replay matched odd-interaction corrections on sealed composition roles."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from math import tanh
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


STUDY = "kam-three-factor-query-binding-v1"
SEEDS = (731571, 731573, 731579, 731581, 731587, 731591, 731597, 731599)
LANES = ("colocated", "split")
ARMS = ("affine", "silu", "shifted_odd", "cubic")
AGES = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
MAGNITUDES = np.asarray((.50, .72, 1., 1.35, 1.62, 1.90))
SIGNS = np.asarray(list(product((-1., 1.), repeat=4)))
WIDTH, HIDDEN, BATCH = 12, 12, 12
TOLERANCE = 1e-9
DERIVATIVE = tanh(.5) + .5*(1-tanh(.5)**2)
MASKS = torch.tensor(((1, 0, 0, 0), (1, 1, 0, 0), (1, 1, 1, 0), (1, 1, 0, 1)), dtype=torch.float64)


def serialize(value):
    return (json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)+"\n").encode()


def rng(seed, stream):
    return np.random.default_rng(np.random.SeedSequence([seed, stream]))


def basis(seed):
    return np.linalg.qr(rng(seed, 0).normal(size=(WIDTH, WIDTH)))[0]


def cells(role):
    return [triple for triple in product(range(6), repeat=3) if sum(triple)%3 == role]


def role_audit():
    roles = [cells(i) for i in range(3)]
    assert len(set().union(*map(set, roles))) == sum(map(len, roles)) == 216
    for role in roles:
        for i, j in ((0, 1), (0, 2), (1, 2)):
            assert {(triple[i], triple[j]) for triple in role} == set(product(range(6), repeat=2))
    return {name: triples for name, triples in zip(("fit", "development", "held"), roles, strict=True)}


def panel(seed, chart, role, lane, stress=False):
    selected = np.asarray(cells(role)).repeat(3, axis=0)
    factors = MAGNITUDES[selected][:, None, :]*SIGNS[None, :, :3]
    noise = rng(seed, 33 if stress else 30+role).normal(scale=.48 if stress else .24,
                                                       size=(len(selected), 1, WIDTH-3))
    noise = noise*SIGNS[None, :, 3:]
    view = factors.copy()
    multiplier = np.ones_like(factors[..., 0])
    if lane == "split":
        multiplier = factors[..., 2].copy()
        view[..., 2] = 0
    query = np.concatenate((view, noise), axis=-1) @ chart
    label = np.sign(factors.prod(axis=-1))
    measured = (query @ chart.T)[..., :3]
    witness = measured[..., 0]*measured[..., 1]
    witness *= measured[..., 2] if lane == "colocated" else multiplier
    assert np.all(label*witness > TOLERANCE)
    assert np.array_equal(query[:, ::-1], -query)
    return tuple(torch.from_numpy(x) for x in (query, multiplier, label))


class Head(nn.Module):
    def __init__(self, initial):
        super().__init__()
        self.inward = nn.Parameter(initial.clone())
        self.outward = nn.Parameter(initial.new_zeros(HIDDEN))

    def terms(self, query):
        a = query @ self.inward.T
        even = a*torch.tanh(a/2)
        plus, minus = a+1, a-1
        shifted = DERIVATIVE*a - (plus*torch.tanh(plus/2)-minus*torch.tanh(minus/2))/2
        return torch.stack((a, even, shifted, a.pow(3)/6), dim=-1)

    def forward(self, query, multiplier, arm):
        activation = self.terms(query) @ MASKS[ARMS.index(arm)]
        return (activation @ self.outward)*multiplier


def strict(signed):
    return float((signed > TOLERANCE).all(dim=1).double().mean())


@torch.no_grad()
def assess(model, data, arm, lane):
    query, multiplier, label = data
    components = (model.terms(query).transpose(-1, -2) @ model.outward)*multiplier[..., None]
    full = model(query, multiplier, arm)
    recomposed = components @ MASKS[ARMS.index(arm)]
    assert torch.allclose(recomposed, full, atol=1e-11, rtol=1e-11)
    assert torch.equal(recomposed*label > TOLERANCE, full*label > TOLERANCE)
    correction_column = {"shifted_odd": 2, "cubic": 3}.get(arm)
    addition = torch.zeros_like(full) if correction_column is None else components[..., correction_column]
    remaining = full if correction_column is None else components[..., 0]+components[..., 1]
    odd = (full-full.flip(dims=(1,)))/2
    if lane == "colocated":
        assert strict(remaining*label) == 0
        if arm in ("silu", "affine"):
            assert torch.allclose(odd, components[..., 0], atol=1e-11, rtol=1e-11)
    return {"strict": strict(full*label), "nll": float(F.softplus(-full*label).mean()),
            "margin": float((full*label).mean()), "remove_odd_addition_strict": strict(remaining*label),
            "isolate_odd_addition_strict": strict(addition*label), "antipodal_score_odd_strict": strict(odd*label),
            "odd_target_interaction": float((odd*label).mean()),
            "odd_addition_rms": float(addition.square().mean().sqrt())}


def tensor_digest(values):
    return sha256(b"".join(t.detach().cpu().contiguous().numpy().tobytes() for t in values)).hexdigest()


def fit(out):
    out.mkdir(mode=0o700)
    deck = role_audit()
    plans, records = [], {}
    for seed in SEEDS:
        chart = basis(seed)
        initial = torch.from_numpy(rng(seed, 1).normal(scale=.24, size=(HIDDEN, WIDTH)))
        schedule = rng(seed, 2).integers(len(cells(0))*3, size=(AGES[-1], BATCH))
        plans.append({"seed": seed, "order_sha256": sha256(schedule.tobytes()).hexdigest(),
                      "inward_sha256": tensor_digest((initial,))})
        for lane in LANES:
            training, development = (panel(seed, chart, role, lane) for role in (0, 1))
            for i, arm in enumerate(ARMS):
                model = Head(initial)
                opt = torch.optim.AdamW(model.parameters(), lr=.006, weight_decay=.01)
                checkpoints, dev = {}, {}
                for update in range(AGES[-1]+1):
                    if update in AGES:
                        checkpoints[update] = tuple(p.detach().clone() for p in model.parameters())
                        dev[update] = assess(model, development, arm, lane)
                    if update == AGES[-1]:
                        break
                    query, factor, labels = (x[schedule[update]] for x in training)
                    opt.zero_grad(set_to_none=True)
                    loss = F.softplus(-model(query, factor, arm)*labels).mean()
                    loss.backward()
                    opt.step()
                name = f"{seed}-{lane}-{arm}"
                target = out/f"{name}.pt"
                torch.save(checkpoints, target)
                records[name] = {"sha256": sha256(target.read_bytes()).hexdigest(),
                                 "tensor_shas": {age: tensor_digest(tensors) for age, tensors in checkpoints.items()},
                                 "development": dev}
    lock = {"study": STUDY, "torch": str(torch.__version__), "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "role_audit": deck, "seed_plans": plans, "records": records}
    data = serialize(lock)
    (out/"fit.lock.json").write_bytes(data)
    print(sha256(data).hexdigest())


def held(out, pin, result):
    raw = (out/"fit.lock.json").read_bytes()
    assert sha256(raw).hexdigest() == pin
    lock = json.loads(raw)
    assert lock["study"] == STUDY and lock["torch"] == str(torch.__version__)
    assert lock["source_sha256"] == sha256(Path(__file__).read_bytes()).hexdigest()
    assert lock["role_audit"] == json.loads(serialize(role_audit()))
    loaded = {}
    asserted = {f"{seed}-{lane}-{arm}" for seed in SEEDS for lane in LANES for arm in ARMS}
    assert set(lock["records"]) == asserted
    for name, record in lock["records"].items():
        path = out/f"{name}.pt"
        assert sha256(path.read_bytes()).hexdigest() == record["sha256"]
        states = torch.load(path, map_location="cpu", weights_only=True)
        assert tuple(states) == AGES
        assert all(tensor_digest(tensors) == record["tensor_shas"][str(age)] for age, tensors in states.items())
        loaded[name] = states

    panels = {}
    for lane in LANES:
        lanes = {}
        for stress in (False, True):
            report = {}
            for seed in SEEDS:
                data = panel(seed, basis(seed), 2, lane, stress=stress)
                for arm in ARMS:
                    model = Head(torch.zeros((HIDDEN, WIDTH), dtype=torch.float64))
                    values = {}
                    for age, weights in loaded[f"{seed}-{lane}-{arm}"].items():
                        with torch.no_grad():
                            for parameter, weight in zip(model.parameters(), weights, strict=True):
                                parameter.copy_(weight)
                        values[age] = assess(model, data, arm, lane)
                    report[f"{seed}:{arm}"] = values
            lanes["double_nuisance" if stress else "held"] = report
        panels[lane] = lanes
    deltas = {}
    for lane, exams in panels.items():
        data = exams["held"]
        x = np.log2(np.asarray(AGES[1:]))
        differences = {"strict": [], "nll": []}
        for seed in SEEDS:
            first, second = (data[f"{seed}:{arm}"] for arm in ("shifted_odd", "silu"))
            for metric, effects in differences.items():
                curve = [first[age][metric]-second[age][metric] for age in AGES[1:]]
                effects.append(float(np.trapezoid(curve, x=x)/(x[-1]-x[0])))
        draws = rng(732607, 3).integers(len(SEEDS), size=(20000, len(SEEDS)))
        deltas[lane] = {metric: {"mean": float(np.mean(values)), "by_seed": values,
                         "ci95": np.quantile(np.asarray(values)[draws].mean(axis=1), (.025, .975)).tolist()}
                        for metric, values in differences.items()}
    data = serialize({"study": STUDY, "fit_lock_sha256": pin, "seeds": SEEDS, "ages": AGES,
                      "groups_per_fit_role": len(cells(2))*3, "panels": panels, "area_contrast": deltas})
    with result.open("xb") as handle:
        handle.write(data)
    print(sha256(data).hexdigest())


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    sub.add_parser("fit").add_argument("directory", type=Path)
    replay = sub.add_parser("held")
    replay.add_argument("directory", type=Path)
    replay.add_argument("fit_sha256")
    replay.add_argument("result", type=Path)
    args = parser.parse_args()
    if args.phase == "fit":
        fit(args.directory)
    else:
        held(args.directory, args.fit_sha256, args.result)
