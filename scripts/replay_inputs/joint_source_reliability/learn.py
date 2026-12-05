"""Matched physical filters and GRU with reproducible fit / held phases."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from exact import NOMINAL, SHIFT, active_tilt, confidence, draw, forward, mean_ci, score

SEEDS = (321, 432, 543, 654, 765)
AGES = (0, 32, 64, 128, 256)
ARMS = ("joint", "factorized", "gru")
BATCH = 96
BADGES = np.array([[1., 1.], [1., -1.], [-1., 1.]])


class PhysicalFilter(nn.Module):
    def __init__(self, project):
        super().__init__()
        self.emission = nn.Sequential(nn.Linear(6, 10), nn.Tanh(), nn.Linear(10, 4))
        self.direct = nn.Parameter(torch.zeros(4))
        self.rates = nn.Parameter(torch.tensor([1.05, 1.5, -0.30]))
        self.project = project

    def forward(self, x, trace=False):
        meta = torch.cat((x[:, :, 2:6], x[:, :, 6:].abs()), dim=-1)
        side = torch.cat((meta[:, :, :2]*meta[:, :, 2:4], meta[:, :, 4:]), dim=-1)
        selected = torch.cat((x[:, :, :2], x[:, :, 6:]), dim=-1)
        strength = torch.sigmoid(.5 + self.emission(meta) + self.direct * side) * selected
        keep_t, keep_c, center = self.rates.sigmoid().unbind()
        center = 2*center-1
        innovation = (1-keep_c)*center
        truth = x.new_zeros(len(x))
        orient = center.expand_as(truth)
        coupling = x.new_zeros(len(x))
        outs, saved, state, drop, restored = [], [], [], [], []
        for packet in strength.unbind(dim=1):
            e1, e2, et, ec = packet.unbind(dim=-1)
            coupling = keep_t*(keep_c*coupling+innovation*truth)
            truth = keep_t*truth
            orient = keep_c*orient+innovation
            for e in (e1, e2):
                coupling, truth, orient = active_tilt(coupling, truth, orient, e)
            truth, orient, coupling = active_tilt(truth, orient, coupling, et)
            if trace:
                saved.append(torch.stack((truth, orient, coupling), dim=-1))
                _, removed_truth, _ = active_tilt(orient, truth, orient*truth, ec)
                _, restored_truth, _ = active_tilt(orient, truth, saved[-1][:, 2], ec)
                drop.append(removed_truth)
                restored.append(restored_truth)
            orient, truth, coupling = active_tilt(orient, truth, coupling, ec)
            if trace:
                state.append(torch.stack((truth, orient, coupling), dim=-1))
            outs.append(truth)
            if self.project:
                coupling = truth*orient
        probability = (torch.stack(outs, 1)+1)*.5
        if trace:
            return probability, dict(before=torch.stack(saved, 1), state=torch.stack(state, 1),
                                     removed=(torch.stack(drop, 1)+1)*.5,
                                     restored=(torch.stack(restored, 1)+1)*.5)
        return probability


class DirectGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = nn.GRU(8, 3, batch_first=True)
        self.readout = nn.Linear(3, 1)

    def forward(self, x):
        return self.readout(self.core(x)[0]).squeeze(-1).sigmoid()


def spawn(arm, seed):
    torch.manual_seed(seed)
    model = DirectGRU() if arm == "gru" else PhysicalFilter(arm == "factorized")
    assert sum(p.numel() for p in model.parameters()) == 121
    return model


def batches(seed):
    r = np.random.default_rng(seed+731_000)
    for _ in range(AGES[-1]):
        index = r.integers(0, len(BADGES), size=BATCH)
        tape, targets = draw(int(r.integers(0, 2**45)), BATCH, 24, NOMINAL, BADGES[index])
        yield torch.as_tensor(tape, dtype=torch.float32), torch.as_tensor(targets, dtype=torch.float32)


def write(path, value):
    with path.open("x") as stream:
        stream.write(json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+"\n")


def hashfile(path):
    return sha256(path.read_bytes()).hexdigest()


def setting():
    root = Path(__file__).resolve().parent
    return {key: hashfile(root / key) for key in ("learn.py", "exact.py", "LEARNING.md")}


def fit_one(root, arm, seed):
    root.mkdir(parents=True, exist_ok=True)
    folder = root / f"{arm}-{seed}"
    folder.mkdir(exist_ok=False)
    model = spawn(arm,seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=.008)
    log = {}
    start = perf_counter()
    exposure_hash = sha256()

    def snapshot(age):
        torch.save(model.state_dict(), folder / f"{age}.pt")

    snapshot(0)
    for i, (data, labels) in enumerate(batches(seed), 1):
        exposure_hash.update(data.numpy().tobytes())
        exposure_hash.update(labels.numpy().tobytes())
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy(model(data), labels)
        loss.backward()
        optimizer.step()
        if i in AGES:
            log[str(i)] = loss.item()
            snapshot(i)
    write(folder / "receipt.json", dict(arm=arm, seed=seed, elapsed=perf_counter()-start,
                                          exposure=AGES[-1]*BATCH*24, tape_hash=exposure_hash.hexdigest(),
                                          last_batch_logged=log, setting=setting(), params=121,
                                          hashes={str(age):hashfile(folder/f"{age}.pt") for age in AGES}))


def seal(root, output):
    receipts = {}
    for seed in SEEDS:
        hashes = set()
        for arm in ARMS:
            folder = root / f"{arm}-{seed}"
            item = json.loads((folder/"receipt.json").read_text())
            assert (item["arm"],item["seed"]) == (arm,seed)
            assert item["setting"] == setting()
            assert item["hashes"] == {str(age):hashfile(folder/f"{age}.pt") for age in AGES}
            assert item["exposure"] == AGES[-1]*BATCH*24
            hashes.add(item["tape_hash"])
            receipts[folder.name] = {key:item[key] for key in item if key != "elapsed"}
        assert len(hashes)==1, "mismatched targets or data order"
        assert receipts[f"joint-{seed}"]["hashes"]["0"] == receipts[f"factorized-{seed}"]["hashes"]["0"]
    write(output, dict(setting=setting(), receipts=receipts))


def load(root, arm, seed, age, seal_data):
    path = root / f"{arm}-{seed}" / f"{age}.pt"
    assert hashfile(path) == seal_data["receipts"][f"{arm}-{seed}"]["hashes"][str(age)]
    model = spawn(arm, seed)
    model.load_state_dict(torch.load(path, weights_only=True))
    model.eval()
    return model


def datasets():
    r = np.random.default_rng(99110)
    badges = BADGES[r.integers(0, len(BADGES), size=3072)]
    return dict(nominal=(20101, 24, NOMINAL, badges),
                composition=(20102, 24, NOMINAL, (-1, -1)),
                shifted=(20103, 48, SHIFT, (-1, -1)))


def contrasts(regret, competitor):
    effects = np.stack(regret[competitor]) - np.stack(regret["joint"])
    return dict(episode_ci=mean_ci(effects.mean(axis=0)), seed_ci=mean_ci(effects.mean(axis=1)),
                per_seed=effects.mean(axis=1).tolist(), positive_seeds=int((effects.mean(axis=1)>0).sum()))


@torch.no_grad()
def evaluate(root, sealed):
    config = json.loads(sealed.read_text())
    assert config["setting"] == setting()
    held = {}
    for name, (seed_id, length, world, badges) in datasets().items():
        x, labels = draw(seed_id, 3072, length, world, badges)
        oracle = (1+forward(x, world)[:, :, 0])/2
        base = score(oracle, oracle)
        tensor = torch.as_tensor(x, dtype=torch.float32)
        names = np.where(x[:, :, 7]!=0)
        sham = np.where(x[:, :, 7]==0)
        by_age = {}
        for age in AGES:
            regrets = {arm:[] for arm in ARMS}
            results = {arm:[] for arm in ARMS}
            repair = []
            for seed in SEEDS:
                for arm in ARMS:
                    model = load(root, arm, seed, age, config)
                    if arm=="joint":
                        predicted, trace = model(tensor, trace=True)
                        removed = trace["removed"].numpy()
                        restored = trace["restored"].numpy()
                        np.testing.assert_array_equal(restored, predicted.numpy())
                        np.testing.assert_array_equal(removed[sham], predicted.numpy()[sham])
                        repair.append((score(removed,oracle)-score(predicted.numpy(),oracle)).mean(axis=1))
                    else:
                        predicted = model(tensor)
                    p = predicted.numpy().astype(np.float64)
                    regrets[arm].append((score(p, oracle)-base).mean(axis=1))
                    results[arm].append(dict(sample_nll=float(score(p,labels).mean()),
                                             calibration=confidence(p,labels)))
                    if arm=="joint":
                        results[arm][-1]["audit_probability_move"] = float(abs(p-removed)[names].mean())
                        if seed==SEEDS[0] and length==24:
                            results[arm][-1]["example"] = dict(
                                state=trace["state"][0].numpy().tolist(),
                                before=trace["before"][0].numpy().tolist(),
                                truth=labels[0].tolist(), orientation_audit=x[0,:,7].tolist(),
                                drop=removed[0].tolist(), oracle=oracle[0].tolist(),
                            )
            by_age[str(age)] = dict(sample_oracle=float(score(oracle,labels).mean()),
                                    regret={arm:float(np.mean(vals)) for arm,vals in regrets.items()},
                                    effects={a:contrasts(regrets,a) for a in ARMS[1:]},
                                    removal=mean_ci(np.asarray(repair).mean(axis=0)), models=results)
        held[name] = by_age
    primary = held["composition"]["256"]["effects"]["factorized"]
    shifted = held["shifted"]["256"]["effects"]["factorized"]
    return dict(panels=held, primary_pass=primary["episode_ci"][0]>=.01
                and primary["episode_ci"][1]>0 and primary["positive_seeds"]>=4
                and shifted["episode_ci"][0]>0, seal_hash=hashfile(sealed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "seal", "held"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.mode=="fit":
        fit_one(args.root,args.arm,args.seed)
    elif args.mode=="seal":
        seal(args.root,args.receipt)
    else:
        write(args.output,evaluate(args.root,args.receipt))
