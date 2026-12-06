"""Compare raw geometry with the actual normalized search directions."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from complement_model import ARMS, HISTORY, Decoder
from joint_train import AGES
from prepare import TARGETS, WINDOW, sha_file
from score_joint import signature
from trace import cka, centered
from train import SEEDS, inputs, read, write


@torch.inference_mode()
def project(net, raw):
    with torch.autocast("cpu", dtype=torch.bfloat16):
        seq = net.embed(raw[:, -257:-1]) + net.position[WINDOW-257:WINDOW-1]
        states = net.norm(net.decoder(seq)[:, -TARGETS:])
        q = net.memory.query(states).float()
        anchors = torch.arange(WINDOW-TARGETS, WINDOW)-160
        prefix = F.pad(net.embed(raw[:, :-1]).float().cumsum(1), (0,0,1,0))
        k = net.memory.key((prefix[:, anchors]-prefix[:, anchors-HISTORY])/HISTORY).float()
    return {"query": q.flatten(0,1).numpy().astype(np.float64),
            "key": k.flatten(0,1).numpy().astype(np.float64)}


def transform(x, mode):
    if mode == "silu":
        x = F.silu(torch.from_numpy(x)).numpy()
    if mode == "product":
        x = np.square(x)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-15)


def axes(x):
    _, s, v = np.linalg.svd(centered(x), full_matrices=False)
    var = s**2
    basis = v[:2].T
    peak = np.abs(basis).argmax(axis=0)
    basis = basis * np.sign(basis[peak,[0,1]])
    return float(var.sum()**2/(var@var)), float(var[:2].sum()/var.sum()), basis


def distances(a):
    squares = (a*a).sum(1)
    d = np.maximum(squares[:, None]+squares[None]-2*a@a.T, 0.)
    np.fill_diagonal(d,np.inf)
    return d


def view(full, reduced, pairs):
    a, b = pairs
    reduced_dist = distances(reduced)
    k_ref = np.argpartition(full, 10, axis=1)[:, :10]
    k_view = np.argpartition(reduced_dist, 10, axis=1)[:, :10]
    overlap = (k_ref[:,:,None]==k_view[:,None,:]).any(2).mean()
    valid = a != b
    corr = np.corrcoef(np.sqrt(full[a[valid],b[valid]]), np.sqrt(reduced_dist[a[valid],b[valid]]))[0,1]
    return dict(distance_correlation=float(corr), neighbor_overlap=float(overlap))


def geometry(rows, raw, mode, rng):
    first = centered(rows[0])
    final = rows[-1].mean(0)
    fixed = axes(rows[-1])[2]
    random = np.linalg.qr(rng.normal(size=fixed.shape))[0]
    pairs = rng.integers(len(first), size=(2,4096))
    obs = np.sort(rng.choice(len(first), 60, replace=False))
    out = {}
    for step, row, parent in zip(AGES, rows, raw, strict=True):
        dim, frac, best = axes(row)
        d = distances(row)
        projected = (row-final)@fixed
        norm = np.linalg.norm(parent,axis=1)
        out[str(step)] = dict(dimension=dim, two_fraction=frac, mode=mode,
             resultant=float(np.linalg.norm(row.mean(0))), alignment=cka(first, centered(row)),
             raw_dimension=axes(parent)[0], raw_norm_quantiles=np.quantile(norm,[.1,.5,.9]).tolist(),
             final_plane=view(d, projected,pairs), fitted_plane=view(d, centered(row)@best,pairs),
             random_plane=view(d, centered(row)@random,pairs), positions=projected[obs].tolist())
    return out


def run(root, prior, arm, seed):
    seal = root/"SEALED.json"
    assert signature(root,prior)==read(seal)
    side = root/"geometry"
    source = inputs(prior/"tape",prior/"bank","test",torch.device("cpu"))
    take = np.random.default_rng(625001).permutation(len(source[0]))[:32]
    raw = source[0][take]
    indices = np.sort(np.random.default_rng(625071).choice(len(raw)*TARGETS,768,replace=False))
    report = read(root/"runs"/f"{seed}-{arm}.json")
    gpu = read(side/"results"/f"{seed}-{arm}.json")
    assert gpu["seal"]==sha_file(seal)
    net = Decoder(arm,seed).eval()
    all_rows = {"query":[], "key":[]}
    parity = {}
    for age in AGES:
        path = root/"runs"/f"{seed}-{arm}-{age}.pt"
        assert sha_file(path)==report["ages"][str(age)]["sha256"]
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        batches = [project(net,raw[i:i+4].long()) for i in range(0,len(raw),4)]
        delta = {}
        for kind, rows in all_rows.items():
            z = np.concatenate([d[kind] for d in batches])[indices]
            rows.append(z)
            delta[kind] = axes(z)[0]-gpu["ages"][str(age)]["geometry"][kind]["dimension"]
        parity[str(age)] = delta
    output={}
    for kind, rows in all_rows.items():
        modes=("direction","silu") if arm=="silu" else ("direction","product") if arm=="product" else ("direction",)
        output[kind]={m:geometry([transform(r,m) for r in rows],rows,m,np.random.default_rng(528129))
                      for m in modes}
    out = side/"angular"
    out.mkdir(exist_ok=True)
    write(out/f"{seed}-{arm}.json",dict(seed=seed,arm=arm,ages=output,raw_dimension_delta=parity,
        probe=sha_file(side/"ANGULAR_PROTOCOL.md"), seal=sha_file(seal), cpu=torch.__version__))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("arm",choices=ARMS)
    p.add_argument("seed",type=int,choices=SEEDS)
    a = p.parse_args()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    run(a.root,a.prior,a.arm,a.seed)
