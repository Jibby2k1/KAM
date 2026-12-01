#!/usr/bin/env python3
"""Compute exact layerwise predictive sensitivity and intervene on fresh episodes."""

import argparse
from pathlib import Path

import numpy as np
import torch

from audit_kam_markov_fisher import metrics, stable_softmax
from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import D, OPTIONS, ROOT, SEEDS, TASKS, WIDTH, bundle_hash, file_hash, generate, model
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld08-mixed-fisher-v1"
ARMS = ("K1", "T1")
AGES = (0, 1024, 4096)
SPLITS = {"development": (891659, 5303, 128), "test": (891677, 5351, 256)}
RANK = 4
RADIUS = .25
TASK_IDS = (1, 2, 3)
SOURCE = ("scripts/audit_kam_mixed_fisher.py", "scripts/audit_kam_markov_fisher.py",
          "scripts/kam_mixed_capability_acquisition.py")


def panels(split):
    seed, index, n = SPLITS[split]
    panel = generate(seed, index, n, WIDTH)
    pins = {t: bundle_hash(*v) for t, v in zip(TASKS, panel, strict=True)}
    return [(torch.as_tensor(x, dtype=torch.long), y) for x, y in panel], pins


def freeze(work, fits):
    work.mkdir(parents=True, exist_ok=True)
    sig = file_hash(fits/"manifest.json")
    fit = {}
    for arm in ARMS:
        for seed in SEEDS:
            key = f"{arm}-{seed}"
            path = fits/key/"outcome.json"
            row = read(path)
            assert row["manifest_sha256"] == sig
            ages = {str(a): row["trace"][str(a)]["checkpoint_sha256"] for a in AGES}
            assert all(file_hash(fits/key/f"{a}.pt") == h for a, h in ages.items())
            fit[key] = {"receipt": file_hash(path), "models": ages}
    write_json(work/"manifest.json", {
        "protocol": PROTOCOL, "sources": {p: file_hash(ROOT/p) for p in SOURCE},
        "parent_manifest_sha256": sig, "fit": fit, "width": WIDTH, "tasks": [TASKS[i] for i in TASK_IDS],
        "development_test_hashes": {s: panels(s)[1] for s in SPLITS},
        "target": "last query position at each decoder block output before any memory residual",
        "estimands": ["uncentered logit AGOP", "centered logit AGOP", "model predictive Fisher"],
        "rank": RANK, "absolute_perturbation_l2": RADIUS, "symmetric_directions": True,
        "primary": "final checkpoint, block one, association predictive KL under Fisher top vs random",
        "threshold_ratio": 1.25,
    })


def at_block(net, layer, x, edit):
    handle = net.blocks[layer].register_forward_hook(edit)
    try:
        return net(x)[:, -1, :OPTIONS]
    finally:
        handle.remove()


def jacobians(net, layer, rows):
    parts = [[], [], []]
    for x in rows.split(32):
        features = []

        def detach(_module, _inputs, output):
            features.append(output.detach().requires_grad_(True))
            return features[0]

        scores = at_block(net, layer, x, detach)
        h = features[0]
        derivs = [torch.autograd.grad(scores[:, j].sum(), h, retain_graph=j<OPTIONS-1)[0][:, -1]
                  for j in range(OPTIONS)]
        for dst, src in zip(parts, (scores, h[:, -1], torch.stack(derivs, dim=1)), strict=True):
            dst.append(src.detach().double().numpy())
    return (np.concatenate(p, axis=0) for p in parts)


@torch.inference_mode()
def run_batch(net, layer, x, step=None):
    if step is None:
        return net(x)[:, -1, :OPTIONS]

    def perturb(_module, _inputs, output):
        edited = output.clone()
        edited[:, -1] += step
        return edited

    return at_block(net, layer, x, perturb)


def record_displacement(net, layer, x, y, direction, baseline):
    shifts = torch.as_tensor(RADIUS*np.concatenate([direction.T, -direction.T], axis=0), dtype=torch.float32)
    probs = np.exp(baseline)
    kl, nll = [], []
    for r in shifts:
        observed = torch.cat([run_batch(net, layer, chunk, r) for chunk in x.split(64)]).double().log_softmax(-1).numpy()
        kl.append((probs*(baseline-observed)).sum(axis=-1))
        nll.append((baseline-observed)[np.arange(len(y)), y])
    return np.mean(kl, axis=0).tolist(), np.mean(nll, axis=0).tolist()


def spectrum(matrix):
    e, u = np.linalg.eigh(matrix)
    e = e.clip(min=0.)
    p = e/e.sum() if e.sum() else e
    entropy = -sum(p[p>0]*np.log(p[p>0]))
    return {"eigenvalues": e[::-1].tolist(), "trace": float(e.sum()),
            "effective_rank": float(np.exp(entropy)) if e.sum() else 0.}, u


def run(work, fits, arm, seed):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    lock_path = work/"manifest.json"
    lock = read(lock_path)
    sig = file_hash(lock_path)
    assert lock["protocol"] == PROTOCOL and all(file_hash(ROOT/p) == h for p,h in lock["sources"].items())
    assert file_hash(fits/"manifest.json") == lock["parent_manifest_sha256"]
    key = f"{arm}-{seed}"
    locked_fit = lock["fit"][key]
    parent = fits/key
    assert file_hash(parent/"outcome.json") == locked_fit["receipt"]
    boxes = {}
    for split in SPLITS:
        boxes[split], keys = panels(split)
        assert keys == lock["development_test_hashes"][split]
    result = {}
    net = model(seed, arm, "cpu").requires_grad_(False)
    for age in AGES:
        checkpoint = parent/f"{age}.pt"
        assert file_hash(checkpoint) == locked_fit["models"][str(age)]
        net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
        for layer in range(len(net.blocks)):
            for i in TASK_IDS:
                dev = boxes["development"][i][0]
                test, target = boxes["test"][i]
                rng = np.random.default_rng(np.random.SeedSequence([894511, seed, age, layer, i]))
                reference = torch.cat([run_batch(net, layer, x) for x in test.split(64)]).double().log_softmax(-1).numpy()
                logits, h, j = jacobians(net, layer, dev)
                probs = stable_softmax(logits)
                g = metrics(j, probs)
                shifted = metrics(j+rng.normal(size=(len(dev), 1, D)), probs)
                for moment in ("centered_agop", "fisher"):
                    np.testing.assert_allclose(g[moment], shifted[moment], rtol=1e-10, atol=1e-12)
                z = h-h.mean(axis=0)
                g["covariance"] = z.T@z/(len(z)-1)
                spectra = {k: spectrum(v) for k, v in g.items()}
                exact = spectra["fisher"][1][:, -RANK:]
                spaces = {"fisher": exact, "low_fisher": spectra["fisher"][1][:, :RANK],
                          "covariance": spectra["covariance"][1][:, -RANK:],
                          "centered_agop": spectra["centered_agop"][1][:, -RANK:],
                          "random": np.linalg.qr(rng.standard_normal((D,RANK)))[0]}
                basis = rng.standard_normal((D, RANK+8))
                for _ in range(2):
                    basis = np.linalg.qr(g["fisher"]@basis)[0]
                estimate = basis@spectrum(basis.T@g["fisher"]@basis)[1][:, -RANK:]
                overlaps = {name: float(np.square(exact.T@u).sum()/RANK) for name,u in spaces.items()}
                observed = {}
                for label, u in spaces.items():
                    kl, nll = record_displacement(net, layer, test, target, u, reference)
                    observed[label] = {"predictive_kl": kl, "gold_nll_delta": nll,
                                       "quadratic_dev_prediction": float(.5*RADIUS**2*np.trace(u.T@g["fisher"]@u)/RANK)}
                s = torch.as_tensor(exact[:, -1]*.001, dtype=torch.float32)
                delta = (run_batch(net, layer, dev[:8], s)-run_batch(net, layer, dev[:8], -s)).double().numpy()/2
                direct = j[:8]@s.double().numpy()
                result[f"{age}-{layer}-{TASKS[i]}"] = {
                    "spectra": {k: e for k, (e, _) in spectra.items()}, "angles": overlaps,
                    "estimated_fisher_alignment": float(np.square(exact.T@estimate).sum()/RANK),
                    "vjp_directional_max_abs_error": float(np.abs(delta-direct).max()),
                    "vjp_directional_relative_l2_error": float(np.linalg.norm(delta-direct)/max(np.linalg.norm(direct), 1e-12)),
                    "responses": observed, "mean_activation_norm": float(np.linalg.norm(h, axis=1).mean()),
                }
    write_json(work/f"ld-mixed-fisher-{key}.json", {
        "protocol": PROTOCOL, "manifest_sha256": sig, "arm": arm, "seed": seed, "results": result,
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", "run"))
    p.add_argument("work", type=Path)
    p.add_argument("fits", type=Path)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--seed", type=int, choices=SEEDS)
    a = p.parse_args()
    if a.phase == "freeze":
        freeze(a.work, a.fits)
    else:
        run(a.work, a.fits, a.arm, a.seed)
