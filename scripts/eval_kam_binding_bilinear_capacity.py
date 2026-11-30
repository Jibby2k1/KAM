#!/usr/bin/env python3
"""Diagnose shared bilinear capacity on the frozen evidence-binding representations."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json
from run_kam_evidence_binding import CONTROLLED, DEVELOPMENT, DIM, GPU, features, fixture, read

PROTOCOL = "kam-binding-bilinear-capacity-v1"
RIDGES = (1e-8, 1e-6, 1e-4, .002, .02, .2, 2.)
RANKS = (64, DIM)
FROZEN_SCALE = 20.0


def basis(data, view="query"):
    queries = data[view].double()
    delta = (data["keys"][:, 0] - data["keys"][:, 1]).double()
    return queries, delta


def margin(q, key, residual=None):
    z = FROZEN_SCALE * q if residual is None else FROZEN_SCALE * q + q @ residual
    return (z * key[:, None]).sum(dim=-1)


def outcome(score, labels):
    targets = (1 - 2 * labels).double()
    signed = targets * score
    hit = signed > 0
    return {"complete": float(hit.all(dim=1).double().mean()), "point": float(hit.double().mean()),
            "minimum_signed_margin_median": float(signed.min(dim=1).values.median()), "nll": float(F.softplus(-signed).mean())}


def binding_identity(binding):
    encoded_path = binding / "encoded.json"
    encoded = read(encoded_path)
    frozen = binding / "frozen" / "binding-manifest.json"
    assert encoded["binding_manifest_sha256"] == digest(frozen)
    assert encoded["device"] == GPU
    return encoded, frozen


@torch.inference_mode()
def fit(work, binding):
    assert torch.cuda.get_device_name() == GPU
    encoded, frozen = binding_identity(binding)
    train, validation = (features(binding, label, encoded) for label in DEVELOPMENT)
    train_q, train_key = basis(train)
    dev_q, dev_key = basis(validation)
    groups, views, dim = train_q.shape
    assert views == 4 and dim == DIM
    assert not list(work.glob("capacity-scores*.json"))
    q = train_q.flatten(end_dim=1)
    k = train_key.repeat_interleave(views, dim=0)
    targets = (1 - 2 * train["labels"]).flatten().double()
    response = targets - FROZEN_SCALE * (q * k).sum(dim=1)
    assert q.shape == k.shape
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    gram = (q @ q.T) * (k @ k.T)
    gram = (gram + gram.T) * .5
    scale = float(gram.diagonal().mean())
    assert scale > 0
    identity = torch.eye(gram.size(0), dtype=torch.float64, device="cuda")
    candidates = {}
    arrays = {}
    for lam in RIDGES:
        system = gram + (lam * scale) * identity
        lower, info = torch.linalg.cholesky_ex(system)
        assert int(info) == 0, lam
        weights = torch.cholesky_solve(response[:, None], lower)[:, 0]
        relative_residual = float((system @ weights - response).norm() / response.norm())
        assert relative_residual < 1e-5
        delta = q.T @ (weights[:, None] * k)
        u, sv, vt = torch.linalg.svd(delta, full_matrices=False)
        assert torch.isfinite(delta).all()
        for rank in RANKS:
            compressed = delta if rank == DIM else (u[:, :rank] * sv[:rank]) @ vt[:rank]
            key = f"{rank}x{lam:.3g}"
            candidates[key] = {"rank": rank, "ridge": lam, "relative_linear_system_residual": relative_residual,
                "parameter_norm": float(compressed.norm()), "top_singular_value": float(sv[0]),
                "retained_squared_energy": float(sv[:rank].square().sum() / sv.square().sum()),
                "train": outcome(margin(train_q, train_key, compressed), train["labels"]),
                "validation": outcome(margin(dev_q, dev_key, compressed), validation["labels"])}
            arrays[key] = compressed.cpu().numpy()
    choice = {}
    for rank in RANKS:
        choices = [key for key, report in candidates.items() if report["rank"] == rank]
        choice[str(rank)] = min(choices, key=lambda key: (-candidates[key]["validation"]["complete"],
            candidates[key]["validation"]["nll"], -candidates[key]["ridge"]))
    locked = work / "linear-coefficients.npz"
    np.savez_compressed(locked, **{key: arrays[key] for key in choice.values()})
    torch.cuda.synchronize()
    write_json(work / "capacity-choice.json", {"protocol": PROTOCOL, "parent_manifest_sha256": digest(frozen),
        "encoded_sha256": digest(binding / "encoded.json"), "coefficient_archive_sha256": digest(locked),
        "source_sha256": digest(Path(__file__)), "width": DIM, "ranks": RANKS, "gram_diagonal_mean": scale,
        "train_views": groups*views, "fit_and_validation_seconds": perf_counter()-started,
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(), "baseline": {
            "train": outcome(margin(train_q, train_key), train["labels"]),
            "validation": outcome(margin(dev_q, dev_key), validation["labels"])},
        "selected": choice, "candidates": candidates})


@torch.inference_mode()
def test(work, binding):
    assert torch.cuda.get_device_name() == GPU
    encoded, frozen = binding_identity(binding)
    manifest = read(frozen)
    lock = work / "capacity-choice.json"
    selection = read(lock)
    assert selection["protocol"] == PROTOCOL and selection["parent_manifest_sha256"] == digest(frozen)
    assert selection["encoded_sha256"] == digest(binding / "encoded.json") and selection["source_sha256"] == digest(Path(__file__))
    params = work / "linear-coefficients.npz"
    assert digest(params) == selection["coefficient_archive_sha256"]
    with np.load(params, allow_pickle=False) as archive:
        coefficients = {rank: torch.from_numpy(archive[key]).cuda() for rank, key in selection["selected"].items()}
    result = {}
    for panel in sorted(set(encoded["inputs"]) - set(DEVELOPMENT)):
        rows = fixture(binding, manifest, panel)
        vectors = features(binding, panel, encoded)
        assert "labels" not in vectors
        q, k = basis(vectors)
        target = torch.tensor([[v["gold"] for v in r["views"]] for r in rows], device="cuda")
        result[panel] = {"group_ids": [r["id"] for r in rows], "families": [r["family"] for r in rows], "scores": {}}
        for mode, weight in {"frozen": None, **coefficients}.items():
            value = margin(q, k, weight)
            assert torch.equal(value, -margin(q, -k, weight))
            optionally = {}
            if panel in CONTROLLED:
                for name in ("request", "note", "additive"):
                    if name == "additive":
                        variant = (vectors["request"].double() + vectors["note"].double()) / 2
                        variant = F.normalize(variant, dim=-1)
                    else:
                        variant = vectors[name].double()
                    raw = margin(variant, k, weight)
                    assert outcome(raw, target)["complete"] == 0.
                    optionally[name] = outcome(raw, target)
            stats = outcome(value, target)
            result[panel]["scores"][mode] = {"outcome": stats, "invariant_ablation_outcomes": optionally,
                                             "signed_margins": ((1-2*target)*value).cpu().tolist()}
    write_json(work / "capacity-scores.json", {"protocol": PROTOCOL, "parent_manifest_sha256": digest(frozen),
        "choice_sha256": digest(lock), "source_sha256": digest(Path(__file__)), "test": result})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("fit", "test"))
    p.add_argument("work", type=Path)
    p.add_argument("binding", type=Path)
    opts = p.parse_args()
    torch.set_float32_matmul_precision("highest")
    if opts.phase == "fit":
        fit(opts.work, opts.binding)
    else:
        test(opts.work, opts.binding)
