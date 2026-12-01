#!/usr/bin/env python3
"""Test low-rank compression of the matched fitted linear correction."""

import argparse
from itertools import product
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from torch.nn import functional as F

from audit_kam_llama_local_mixers import read_panels, score_panels
from audit_kam_llama_local_rank import RankStack
from audit_kam_natural_data import digest
from eval_kam_wikitext_full import DEVICE
from kam_adapter_preservation import LOW_RATE_KL_RECIPE, SEEDS, key
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld06-rank-truncation-v1"
RANKS = (3, 8, 64)
MAX_NLL = .01


def factors(up, down, ranks):
    q1, r1 = torch.linalg.qr(up, mode="reduced")
    q2, r2 = torch.linalg.qr(down.T, mode="reduced")
    u, s, v = torch.linalg.svd(r1 @ r2.T, full_matrices=False)
    answers = {}
    for r in ranks:
        root = s[:r].sqrt()
        a = (q1 @ u[:, :r]) * root
        b = (v[:r] @ q2.T) * root[:, None]
        answers[r] = (a, b)
    return answers


def fixture():
    rng = torch.Generator().manual_seed(580421)
    u = torch.randn(27, 9, generator=rng, dtype=torch.float64)
    v = torch.randn(9, 27, generator=rng, dtype=torch.float64)
    cases = factors(u, v, (3, 9))
    torch.testing.assert_close(cases[9][0] @ cases[9][1], u @ v, rtol=1e-10, atol=1e-10)
    direct = torch.linalg.svdvals(u @ v)
    lost = (cases[3][0] @ cases[3][1] - u @ v).square().sum()
    torch.testing.assert_close(lost, direct[3:].square().sum(), rtol=1e-10, atol=1e-10)
    return True


def paths(rank, seed):
    return (rank/f"llama-local-rank-{seed}-linear.json",
            rank/f"{seed}-linear"/f"adapter-{key(seed, LOW_RATE_KL_RECIPE, 'linear')}.pt")


def freeze(work, rank):
    base = rank/"llama-local-rank-manifest.json"
    m = read(base)
    locked = {}
    for seed in SEEDS:
        p, q = paths(rank, seed)
        r = read(p)
        assert r["manifest_sha256"] == digest(base) and r["checkpoint_sha256"] == digest(q)
        locked[str(seed)] = {"receipt": digest(p), "weights": digest(q)}
    write_json(work/"linear-truncation-manifest.json", {"protocol": PROTOCOL, "source_sha256": digest(Path(__file__)),
          "parent_sha256": digest(base), "pins": locked, "geometries": m["geometries"], "ranks": RANKS,
          "rank3_natural_loss_margin": MAX_NLL, "double_precision_fixture": fixture()})


def run(work, rank, readers, holdout, original, seed):
    from kam_adapter_preservation import layers_for, load_registered_model

    f = work/"linear-truncation-manifest.json"
    lock = read(f)
    assert lock["protocol"] == PROTOCOL and lock["source_sha256"] == digest(Path(__file__))
    assert digest(rank/"llama-local-rank-manifest.json") == lock["parent_sha256"]
    a, b = paths(rank, seed)
    assert lock["pins"][str(seed)] == {"receipt": digest(a), "weights": digest(b)}
    assert torch.cuda.get_device_name() == DEVICE
    model, _ = load_registered_model(original)
    stack = RankStack(model, "linear", seed=seed, layers=layers_for(model))
    stack.modules.load_state_dict(torch.load(b, map_location="cpu", weights_only=True)["adapter"])
    stack.modules.eval()
    stack.reset()
    inputs = read_panels(lock["geometries"], readers, holdout, original)
    sizes = {str(r): 0 for r in RANKS}
    found = {"native": score_panels(model, inputs)}
    prior = read(a)["nll"]["native"]
    max_drift = max(abs(x - y) for w in prior for k in prior[w]
                    for x, y in zip(prior[w][k], found["native"][w][k], strict=True))
    original_forwards = [m.forward for m in stack.modules]
    matrices = []
    with torch.no_grad():
        for mod in stack.modules:
            up = mod.up.weight.double()
            down = mod.out.weight.double() @ mod.in_projection.weight.double() @ mod.down.weight.double()
            matrices.append(factors(up, down, RANKS))
    try:
        for r in RANKS:
            for mod, per in zip(stack.modules, matrices, strict=True):
                up, down = (x.float() for x in per[r])
                sizes[str(r)] += up.numel() + down.numel()
                def forward(_module, x, upper=up, lower=down):
                    h = F.rms_norm(x, (x.shape[-1],))
                    update = F.linear(F.linear(h, lower), upper)
                    return x + update.to(x.dtype)
                mod.forward = MethodType(forward, mod)
            found[str(r)] = score_panels(model, inputs)
    finally:
        for mod, impl in zip(stack.modules, original_forwards, strict=True):
            mod.forward = impl
        stack.close()
    write_json(work/f"linear-truncation-{seed}.json", {"protocol": PROTOCOL, "source_sha256": lock["source_sha256"],
           "manifest_sha256": digest(f), "seed": seed, "gpu": DEVICE, "records": found,
           "stored_compact_weights": sizes, "native_weights": sum(x.numel() for x in stack.modules.parameters()),
           "maximum_native_replay_window_nll_delta": max_drift})


def summary(work, output):
    p = work/"linear-truncation-manifest.json"
    s = read(p)
    assert s["protocol"] == PROTOCOL and s["source_sha256"] == digest(Path(__file__))
    raw = {p.stem: digest(p)}
    rows = []
    for seed in SEEDS:
        f = work/f"linear-truncation-{seed}.json"
        r = read(f)
        assert r["protocol"] == PROTOCOL and r["source_sha256"] == s["source_sha256"]
        assert r["seed"] == seed and r["manifest_sha256"] == digest(p)
        raw[f.stem] = digest(f)
        rows.append(r)
    rng = np.random.default_rng(580421)
    final = {}
    for w, part in s["geometries"]["panel_counts"].items():
        for corpus, n in part.items():
            ref = np.asarray([p["records"]["native"][w][corpus] for p in rows])
            draws = rng.integers(n, size=(10000, n))
            data = {"native_nll": float(ref.mean())}
            for r in map(str, RANKS):
                sample = np.asarray([p["records"][r][w][corpus] for p in rows])
                delta = sample-ref
                assert delta.shape == (len(SEEDS), n) and np.isfinite(delta).all()
                data[r] = {"nll": float(sample.mean()), "delta_from_native": float(delta.mean()),
                           "by_seed": delta.mean(axis=1).tolist(), "paired95": np.quantile(
                           delta.mean(axis=0)[draws].mean(axis=1), (.025,.975)).tolist()}
            final.setdefault(w,{})[corpus] = data
    pass_by_rank = {}
    for r in map(str, RANKS):
        pass_by_rank[r] = all(final["512"][k][r]["paired95"][1] <= MAX_NLL for k in ("wiki", "code"))
    write_json(output, {"protocol": PROTOCOL, "raw_sha256": raw, "natural_512_pass_by_rank": pass_by_rank,
              "results": final, "native_weights": rows[0]["native_weights"], "compressed_weights": rows[0]["stored_compact_weights"],
              "maximum_native_replay_window_nll_delta": max(row["maximum_native_replay_window_nll_delta"] for row in rows)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("fixture", "freeze", "run", "summary"))
    p.add_argument("work", type=Path)
    p.add_argument("--rank", type=Path)
    p.add_argument("--readers", type=Path)
    p.add_argument("--holdout", type=Path)
    p.add_argument("--original", type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.phase == "fixture":
        print(fixture())
    elif a.phase == "freeze":
        freeze(a.work, a.rank)
    elif a.phase == "run":
        run(a.work, a.rank, a.readers, a.holdout, a.original, a.seed)
    else:
        summary(a.work, a.output)
