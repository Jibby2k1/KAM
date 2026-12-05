"""Fit matched natural-text heads and replay sealed English cue geometry."""

from argparse import ArgumentParser
from hashlib import sha256
from math import tanh
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prepare import CELLS, MANIFEST, packed, sha, signed

SEEDS = (732601, 732607, 732611, 732617, 732623, 732629, 732631, 732637)
AGES = (0, 1, 4, 16, 32, 64, 128, 256)
ARMS = ("affine", "silu", "shifted_odd", "cubic")
LANES = ("joint_text", "separate_effects")
LAWS = torch.tensor(((1,0,0,0), (1,1,0,0), (1,1,1,0), (1,1,0,1)), dtype=torch.float64)
WALSH = 1-2*((CELLS @ CELLS.T) % 2)
ORDER = CELLS.sum(1)
FIRST = WALSH[:,ORDER == 1].astype(np.float64)
PARITY = WALSH[:,-1].astype(np.float64)
WIDTH, HIDDEN = 48, 16
DERIVATIVE = tanh(.5) + .5*(1-tanh(.5)**2)
RUN = "kam-natural-e5-three-factor-fit-v1"


def random(seed, domain):
    return np.random.default_rng(np.random.SeedSequence([seed, domain]))


def read_features(folder, phase, pin=None):
    receipt = folder/"features.safe.json"
    current = sha(receipt)
    if pin is not None and pin != current:
        raise ValueError("Phase receipts changed before fitting")
    meta = signed(receipt, current)
    expected = ("train", "validation") if phase == "fit" else ("test", "hotpot-unseen-train")
    if (meta["study"], meta["encoder_manifest"], meta["phase"], set(meta["panels"])) != (
            "kam-natural-e5-three-factor-features-v1", MANIFEST, phase, set(expected)):
        raise ValueError("Incorrect encoder feature role")
    result = {}
    for role in expected:
        path = folder/f"{role}.npz"
        row = meta["panels"][role]
        if sha(path) != row["sha256"]:
            raise ValueError("Encoded feature words changed")
        with np.load(path, allow_pickle=False) as data:
            q,k,gold = (data[name] for name in ("query", "keys", "gold"))
        n = row["count"]
        if ((q.shape,k.shape,gold.shape) != ((n,8,384),(n,2,384),(n,8))
                or not np.isfinite(q).all() or not np.isfinite(k).all()
                or not np.array_equal((1-2*gold[:, :1])*PARITY, 1-2*gold)):
            raise ValueError("Source values lost the eight-view factorial")
        result[role] = (q.astype(np.float64),k.astype(np.float64),gold)
    return result, current, meta.get("fit_sha256")


def eigenspace(data, count):
    energy, axes = np.linalg.eigh(data.T @ data)
    axes = axes[:, -count:][:, ::-1]
    anchor = axes[np.argmax(abs(axes), axis=0), np.arange(count)]
    axes *= np.sign(anchor)
    return axes, float(energy[-count:].sum()/energy.sum())


def projection(train):
    q, _, _ = train
    q = q.reshape(-1, q.shape[-1])
    mu = q.mean(axis=0)
    axes, retained = eigenspace(q-mu, WIDTH)
    scale = float(np.sqrt(np.mean(np.square((q-mu) @ axes).sum(axis=1))))
    return mu, axes, scale, retained


def panel(data, chart, lane):
    q,k,labels = data
    mean, axes, scale, _ = chart
    if lane == "joint_text":
        coordinates = (q-mean) @ axes/scale
    else:
        first_order = np.einsum("va,gvh->gah",FIRST,q)/8
        separate = np.einsum("va,gah->gvh",FIRST,first_order)
        coordinates = separate @ axes/scale
        if not np.allclose(coordinates[:, ::-1], -coordinates, atol=1e-13):
            raise ValueError("Separate-effect representation changed its antipodal law")
    keys = (k[:,0]-k[:,1]) @ axes
    norm = np.linalg.norm(keys,axis=1)
    if (norm <= 1e-12).any():
        raise ValueError("One archived candidate contrast vanished in the fixed chart")
    return (torch.from_numpy(coordinates), torch.from_numpy(keys / norm[:,None]),
            torch.from_numpy(1-2*labels))


class Head(nn.Module):
    def __init__(self, initial):
        super().__init__()
        self.inward = nn.Parameter(initial.clone())
        self.outward = nn.Parameter(initial.new_zeros(HIDDEN, WIDTH))

    def terms(self, query):
        a = query @ self.inward.T
        ep = a+1
        em = a-1
        shifted = DERIVATIVE*a - (ep*torch.tanh(ep/2) - em*torch.tanh(em/2))/2
        return torch.stack((a,a*torch.tanh(a/2),shifted,a.pow(3)/6),dim=-1)

    def forward(self, q, k, arm):
        native = self.terms(q) @ LAWS[ARMS.index(arm)]
        mapped = q + native @ self.outward
        return (mapped*k[:, None]).sum(-1)


def metrics(scores, sign):
    correct = scores*sign > 1e-9
    orientation = sign[:, :1]
    return {"strict": float(correct.all(1).double().mean()), "point": float(correct.double().mean()),
            "nll": float(F.softplus(-scores*sign).mean()),
            "mean_score_by_surface": (scores*orientation).mean(0).tolist(),
            "target_aligned_score": float((scores*sign).mean())}


@torch.no_grad()
def evaluate(model, data, arm, lane):
    q,k,sign = data
    score = model(q,k,arm)
    answer = metrics(score,sign)
    if lane == "separate_effects" and arm in ("affine","silu"):
        assert answer["strict"] == 0.
    column = {"shifted_odd": 2, "cubic": 3}.get(arm)
    if column is not None:
        native_key = k@model.outward.T
        terms = model.terms(q)
        component = (terms[...,column]*native_key[:, None]).sum(-1)
        remaining = ((terms[...,0]+terms[...,1])*native_key[:,None]).sum(-1)+(q*k[:,None]).sum(-1)
        assert torch.allclose(remaining+component, score, atol=1e-11, rtol=1e-11)
        answer["remove"] = metrics(remaining,sign)
        answer["isolate"] = metrics(component,sign)
        if lane == "separate_effects":
            assert answer["remove"]["strict"] == 0.
    return answer


def tensor_sha(values):
    digest = sha256()
    for tensor in values:
        digest.update(tensor.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def fit(features, output):
    data, feature_sha, commitment = read_features(features,"fit")
    if commitment is not None:
        raise ValueError("Fit data must precede the lock")
    output.mkdir(mode=0o700)
    chart = projection(data["train"])
    chart_file = output/"pca.npz"
    mu,axes,scale,retained = chart
    np.savez(chart_file,mu=mu,axes=axes,scale=scale,retained=retained)
    records = {}
    for lane in LANES:
        training, dev = (panel(data[name],chart,lane) for name in ("train","validation"))
        for seed in SEEDS:
            initial = torch.from_numpy(random(seed,0).normal(scale=.65,size=(HIDDEN,WIDTH)))
            order = random(seed,1).integers(len(training[0]),size=(AGES[-1],16))
            for arm in ARMS:
                model = Head(initial)
                opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
                snapshots = {}
                development = {}
                for step in range(AGES[-1]+1):
                    if step in AGES:
                        snapshots[step] = tuple(p.detach().clone() for p in model.parameters())
                        development[step] = evaluate(model,dev,arm,lane)
                    if step == AGES[-1]:
                        break
                    q,k,sign = (x[order[step]] for x in training)
                    opt.zero_grad(set_to_none=True)
                    loss = F.softplus(-model(q,k,arm)*sign).mean()
                    loss.backward()
                    opt.step()
                name = f"{lane}-{seed}-{arm}"
                target = output/f"{name}.pt"
                torch.save(snapshots,target)
                records[name] = {"state_sha256": sha(target), "tensor_sha256": {a: tensor_sha(s) for a,s in snapshots.items()},
                                 "development": development}
    result = {"study": RUN, "encoder_manifest": MANIFEST, "prepared_fit_sha256": feature_sha,
              "runner_sha256": sha(Path(__file__)), "input_pca_sha256": sha(chart_file), "records": records,
              "torch": str(torch.__version__)}
    path = output/"fit.lock.json"
    path.write_bytes(packed(result))
    print(sha(path),flush=True)


def geometry(data):
    q,k,gold = data
    terms = np.einsum("vc,gvd->gcd",WALSH,q)/8
    sum_by_degree = np.asarray([np.square(terms[:,ORDER==degree]).sum() for degree in range(4)])
    centered = q-q.mean(axis=1,keepdims=True)
    flat = centered.reshape(-1,384)
    axes, fraction = eigenspace(flat,2)
    points = (centered @ axes).mean(axis=0)
    score = np.einsum("gvf,gf->gv",q,k[:,0]-k[:,1])
    raw = metrics(torch.from_numpy(score),torch.from_numpy(1-2*gold))
    return {"original_dot": raw, "input_energy_by_degree": sum_by_degree.tolist(),
            "nonconstant_energy_fractions": (sum_by_degree[1:]/sum_by_degree[1:].sum()).tolist(),
            "projection_two_dimensional_centered_energy_fraction": fraction,
            "group_centered_centroids_2d": points.tolist()}


def held(features, checkpoints, pin, out):
    lock = signed(checkpoints/"fit.lock.json",pin)
    assert lock["study"] == RUN and lock["encoder_manifest"] == MANIFEST
    assert lock["torch"] == str(torch.__version__) and lock["runner_sha256"] == sha(Path(__file__))
    assert sha(checkpoints/"pca.npz") == lock["input_pca_sha256"]
    states = {}
    for lane in LANES:
        for seed in SEEDS:
            for arm in ARMS:
                name = f"{lane}-{seed}-{arm}"
                card = lock["records"][name]
                path = checkpoints/f"{name}.pt"
                assert sha(path) == card["state_sha256"]
                weights = torch.load(path,map_location="cpu",weights_only=True)
                assert tuple(weights) == AGES
                assert all(tensor_sha(value) == card["tensor_sha256"][str(age)] for age,value in weights.items())
                states[lane,seed,arm] = weights
    data, receipt, fit_pin = read_features(features,"held")
    assert fit_pin == pin
    with np.load(checkpoints/"pca.npz",allow_pickle=False) as pca:
        chart = (pca["mu"],pca["axes"],float(pca["scale"]),float(pca["retained"]))
    results = {}
    x = np.log2(np.asarray(AGES[1:]))
    for name, encoded in data.items():
        agenda = {}
        for lane in LANES:
            held_panel = panel(encoded,chart,lane)
            fits = {}
            for seed in SEEDS:
                for arm in ARMS:
                    model = Head(torch.zeros(HIDDEN,WIDTH,dtype=torch.float64))
                    values = {}
                    for age, weights in states[lane,seed,arm].items():
                        with torch.no_grad():
                            for parameter, weight in zip(model.parameters(),weights,strict=True):
                                parameter.copy_(weight)
                        values[age] = evaluate(model,held_panel,arm,lane)
                    fits[f"{seed}:{arm}"] = values
            effects = {}
            draws = random(733193,2).integers(len(SEEDS),size=(20000,len(SEEDS)))
            for metric in ("strict","point","nll"):
                differences = []
                for seed in SEEDS:
                    first,second = (fits[f"{seed}:{arm}"] for arm in ("shifted_odd","silu"))
                    curve = [first[age][metric]-second[age][metric] for age in AGES[1:]]
                    differences.append(float(np.trapezoid(curve,x=x)/(x[-1]-x[0])))
                values = np.asarray(differences)
                effects[metric] = {"mean": float(values.mean()), "by_seed": differences,
                   "ci95": np.quantile(values[draws].mean(1),(.025,.975)).tolist()}
            agenda[lane] = {"fits": fits, "area_contrast": effects}
        results[name] = {"families": len(encoded[0]), "encoder_geometry": geometry(encoded), "lanes": agenda}
    payload = {"study": "kam-natural-e5-three-factor-held-v1", "prepared_held_sha256": receipt, "fit_sha256": pin,
               "ages": AGES, "seeds": SEEDS, "fit_pca_variance_fraction": chart[3], "panels": results}
    with out.open("xb") as handle:
        handle.write(packed(payload))
    print(sha(out),flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    p = ArgumentParser(description=__doc__)
    command = p.add_subparsers(dest="command",required=True)
    t = command.add_parser("fit")
    for name in ("features","output"):
        t.add_argument(name,type=Path)
    h = command.add_parser("held")
    h.add_argument("features",type=Path)
    h.add_argument("checkpoints",type=Path)
    h.add_argument("fit_sha256")
    h.add_argument("output",type=Path)
    args = p.parse_args()
    if args.command == "fit":
        fit(args.features,args.output)
    else:
        held(args.features,args.checkpoints,args.fit_sha256,args.output)
