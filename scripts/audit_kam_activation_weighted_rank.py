#!/usr/bin/env python3
"""Test rank-three compression fitted to adapter activations on disjoint validation input."""

import argparse
from itertools import product
from pathlib import Path
from types import MethodType

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_linear_full_corpora import linear_files
from eval_kam_local_mixer_transfer import DEVICE
from kam_adapter_preservation import SEEDS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld06-activation-weighted-rank-v1"
DOMAINS = ("wiki", "code")
WIDTH = 512
WINDOWS = 32
RANK = 3
REGRESSION = .01
MIN_RECOVERY = .005


def freeze(work, original, ranks):
    source = original / "token-manifest.json"
    parent = ranks / "linear-truncation-manifest.json"
    token_spec = read(source)
    rng = np.random.default_rng(583487)
    chosen = {}
    for domain in DOMAINS:
        name = f"{domain}-validation"
        path = original / f"{name}.u32"
        assert digest(path) == token_spec[name]["sha256"]
        indices = rng.choice(path.stat().st_size // (4 * WIDTH), size=WINDOWS, replace=False)
        chosen[domain] = {"token_sha256": digest(path), "offsets": sorted((indices * WIDTH).tolist())}
    paired = {parent.stem: digest(parent)}
    for seed in SEEDS:
        p = ranks / f"linear-truncation-{seed}.json"
        assert read(p)["manifest_sha256"] == digest(parent)
        paired[p.stem] = digest(p)
    write_json(work / "weighted-rank-manifest.json", {
        "protocol": PROTOCOL, "source_sha256": digest(Path(__file__)), "rank_inputs": paired,
        "token_manifest": digest(source), "validation": chosen, "window_width": WIDTH,
        "rank": RANK, "primary_max_nll": REGRESSION, "min_recovery_nats": MIN_RECOVERY,
    })


def compression_basis(up, joined, covariance, rank):
    import torch

    q, r = torch.linalg.qr(up, mode="reduced")
    values, vectors = torch.linalg.eigh(covariance)
    leading = vectors[:, -rank:]
    return q @ leading, leading.T @ r @ joined, values[-rank:].sum() / values.sum()


def fixture():
    import torch

    rng = torch.Generator().manual_seed(583487)
    a = torch.randn((17, 7), generator=rng, dtype=torch.float64)
    b = torch.randn((7, 17), generator=rng, dtype=torch.float64)
    x = torch.randn((17, 31), generator=rng, dtype=torch.float64)
    r = torch.linalg.qr(a, mode="reduced").R
    y = r @ b @ x
    left, right, fraction = compression_basis(a, b, y @ y.T, RANK)
    residual = ((a @ b @ x - left @ right @ x) ** 2).sum()
    reference = torch.linalg.svdvals(a @ b @ x).square()
    torch.testing.assert_close(residual, reference[RANK:].sum(), atol=1e-8, rtol=1e-10)
    torch.testing.assert_close(fraction, reference[:RANK].sum() / reference.sum(), atol=1e-10, rtol=1e-10)


def run(work, owner, ranks, readers, holdout, original, seed):
    import torch
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from audit_kam_llama_local_mixers import read_panels, score_panels
    from audit_kam_llama_local_rank import RankStack
    from kam_adapter_preservation import layers_for, load_registered_model
    from kam_pretrained_adapters import mixed_precision

    fixture()
    mark = work / "weighted-rank-manifest.json"
    lock = read(mark)
    prior = ranks / "linear-truncation-manifest.json"
    p = read(prior)
    assert lock["source_sha256"] == digest(Path(__file__)) and lock["protocol"] == PROTOCOL
    assert lock["rank_inputs"][prior.stem] == digest(prior)
    assert lock["token_manifest"] == digest(original / "token-manifest.json")
    receipt, checkpoint = linear_files(owner, seed)
    assert p["pins"][str(seed)] == {"receipt": digest(receipt), "weights": digest(checkpoint)}
    assert torch.cuda.get_device_name() == DEVICE
    inputs = read_panels(p["geometries"], readers, holdout, original)
    model, _ = load_registered_model(original)
    stack = RankStack(model, "linear", seed=seed, layers=layers_for(model))
    stack.modules.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["adapter"])
    stack.modules.eval()
    original_forwards = [mod.forward for mod in stack.modules]
    covariances, weights = [], []
    with torch.no_grad():
        for mod, computational_forward in zip(stack.modules, original_forwards, strict=True):
            up = mod.up.weight.double()
            joined = mod.out.weight.double() @ mod.in_projection.weight.double() @ mod.down.weight.double()
            reduced = torch.linalg.qr(up, mode="reduced").R @ joined
            c = reduced.new_zeros((reduced.shape[0], reduced.shape[0]))
            covariances.append(c)
            weights.append((up, joined))

            def collect(_module, states, transform=reduced, cov=c, forward=computational_forward):
                h = F.rms_norm(states, (states.shape[-1],)).double().flatten(0, 1)
                y = h @ transform.T
                cov.add_(y.T @ y)
                return forward(states)

            mod.forward = MethodType(collect, mod)
    captured = []
    try:
        with torch.inference_mode(), mixed_precision(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            for d, record in lock["validation"].items():
                path = original / f"{d}-validation.u32"
                assert digest(path) == record["token_sha256"]
                tape = np.fromfile(path, dtype="<u4")
                test_windows = {tuple(r[:-1]) for r in inputs[WIDTH][d]}
                rows = [tape[i:i + WIDTH].astype(np.int64).tolist() for i in record["offsets"]]
                assert all(tuple(r) not in test_windows for r in rows)
                for part in torch.tensor(rows, device="cuda").split(4):
                    model.model(input_ids=part, use_cache=False)
        for mod, (up, joined), covariance in zip(stack.modules, weights, covariances, strict=True):
            a, b, explained = compression_basis(up, joined, covariance, RANK)
            captured.append(float(explained))
            a, b = a.float(), b.float()

            def forward(_module, states, up=a, down=b):
                h = F.rms_norm(states, (states.shape[-1],))
                return states + F.linear(F.linear(h, down), up).to(states.dtype)

            mod.forward = MethodType(forward, mod)
        scores = score_panels(model, inputs)
    finally:
        for mod, f in zip(stack.modules, original_forwards, strict=True):
            mod.forward = f
        stack.close()
    write_json(work / f"weighted-rank-{seed}.json", {
        "manifest_sha256": digest(mark), "seed": seed, "scores": scores, "calibration_energy_share": captured,
    })


def summary(work, ranks, output):
    mark = work / "weighted-rank-manifest.json"
    lock = read(mark)
    assert lock["source_sha256"] == digest(Path(__file__)) and lock["protocol"] == PROTOCOL
    prior = ranks / "linear-truncation-manifest.json"
    assert lock["rank_inputs"][prior.stem] == digest(prior)
    raw = {mark.stem: digest(mark), prior.stem: digest(prior)}
    reference, new = [], []
    for seed in SEEDS:
        before, after = ranks / f"linear-truncation-{seed}.json", work / f"weighted-rank-{seed}.json"
        assert lock["rank_inputs"][before.stem] == digest(before)
        cell = read(after)
        assert cell["seed"] == seed and cell["manifest_sha256"] == digest(mark)
        reference.append(read(before)["records"])
        new.append(cell)
        raw.update({p.stem: digest(p) for p in (before, after)})
    rng = np.random.default_rng(583487)
    result = {}
    for width, domain in product(("512", "4096"), ("wiki", "code", "math", "govreport", "wikitext")):
        if domain not in new[0]["scores"][width]:
            continue
        x = np.asarray([r["scores"][width][domain] for r in new])
        draws = rng.integers(x.shape[1], size=(10000, x.shape[1]))
        results = {"nll": float(x.mean())}
        for name in ("native", "3"):
            y = np.asarray([r[name][width][domain] for r in reference])
            assert y.shape == x.shape and np.isfinite(x).all() and np.isfinite(y).all()
            delta = x-y
            results[name] = {"mean": float(delta.mean()), "paired95": np.quantile(
                delta.mean(axis=0)[draws].mean(axis=1), (.025, .975)).tolist()}
        result.setdefault(width,{})[domain] = results
    cells = [result["512"][d] for d in DOMAINS]
    primary = all(r["native"]["paired95"][1] <= REGRESSION and
                  r["3"]["mean"] <= -MIN_RECOVERY and r["3"]["paired95"][1] < 0 for r in cells)
    write_json(output, {"protocol": PROTOCOL, "raw_sha256": raw, "results": result, "primary_gate": primary,
                        "calibration_energy_share": [r["calibration_energy_share"] for r in new]})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("fixture", "freeze", "run", "summary"))
    p.add_argument("work", type=Path)
    for arg in ("owner", "ranks", "readers", "holdout", "original", "output"):
        p.add_argument(f"--{arg}", type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS)
    args = p.parse_args()
    if args.phase == "fixture":
        fixture()
    elif args.phase == "freeze":
        freeze(args.work, args.original, args.ranks)
    elif args.phase == "run":
        run(args.work, args.owner, args.ranks, args.readers, args.holdout, args.original, args.seed)
    else:
        summary(args.work, args.ranks, args.output)
