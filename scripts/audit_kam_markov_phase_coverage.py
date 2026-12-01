#!/usr/bin/env python3
"""Audit phase-conditioned length transfer and exact-count sensitivity."""

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import torch

from audit_kam_markov_recency import scores
from kam.data import markov_counterfactuals
from kam.data.markov_counterfactuals import js, last_posterior, triple
from kam.data.markov_induction import episodes
from kam.transformer.positional_controls import TranslatedSinusoid
from kam_learning_dynamics_markov import STATES, construct, hash_file
from kam_markov_phase_matched_curriculum import ARMS, MODES, SEEDS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld04-phase-coverage-v1"
PANEL = 575307
WIDTHS = (64, 128, 256, 512)
ANCHORS = ("native", "-64", "32", "128", "256")
ROWS = 256
FINAL = 4096
SUFFIX = 16
RESCUE_MIN = .02


def stable_digest(x):
    return sha256(x.astype("<i8", copy=False).tobytes()).hexdigest()


def freeze(work, parent):
    prior = parent / "ld-curriculum-manifest.json"
    lock = read(prior)
    reserved = set(sum(lock["cohorts"].values(), []))
    checkpoints = {}
    for seed in SEEDS:
        path = parent / f"ld-curriculum-{seed}.json"
        r = read(path)
        assert r["manifest_sha256"] == hash_file(prior)
        checkpoints[str(seed)] = {"receipt": hash_file(path), "arms": {
            k: v["trace"][str(FINAL)]["snapshot_sha256"] for k, v in r["outcomes"].items()}}
    table, counts = {}, {}
    for w in WIDTHS:
        rng = np.random.default_rng(PANEL + w)
        standard = episodes(split="test", seed=PANEL, batch=w, rows=ROWS, states=STATES, width=w, concentration=.5)
        causal = episodes(split="shifted-test", seed=PANEL, batch=w, rows=ROWS*6, states=STATES, width=w, concentration=.5)
        paths, identities = [], []
        for words, key in zip(causal.symbols[:, :-1], causal.matrix_ids(), strict=True):
            controlled = triple(words, STATES, SUFFIX, rng)
            if controlled is not None:
                paths.append(controlled)
                identities.append(key)
                if len(paths) == ROWS:
                    break
        assert len(paths) == ROWS
        ordinary = standard.symbols[:, :-1]
        paths = np.stack(paths)
        all_ids = set(standard.matrix_ids()) | set(identities)
        assert len(all_ids) == 2 * ROWS and not all_ids & reserved
        reserved |= all_ids
        table[f"ordinary-{w}"] = ordinary
        table[f"causal-{w}"] = paths
        counts[str(w)] = {"ordinary": list(standard.matrix_ids()), "causal": identities}
    inputs = work / "ld-phase-coverage-inputs.npz"
    np.savez_compressed(inputs, **table)
    write_json(work / "ld-phase-coverage-manifest.json", {
        "protocol": PROTOCOL, "source_sha256": hash_file(Path(__file__)),
        "counterfactual_sha256": hash_file(Path(markov_counterfactuals.__file__)),
        "parent_sha256": hash_file(prior), "input_sha256": hash_file(inputs),
        "cell_sha256": {k: stable_digest(v) for k, v in table.items()}, "matrix_ids": counts,
        "checkpoints": checkpoints, "ages": [FINAL], "rows": ROWS, "anchors": ANCHORS, "widths": WIDTHS,
        "primary_mode": "32", "primary_width": 256, "rescue_minimum_nats": RESCUE_MIN,
    })


def run(work, parent, seed):
    record = work / "ld-phase-coverage-manifest.json"
    lock = read(record)
    assert lock["source_sha256"] == hash_file(Path(__file__)) and lock["protocol"] == PROTOCOL
    assert lock["counterfactual_sha256"] == hash_file(Path(markov_counterfactuals.__file__))
    assert lock["parent_sha256"] == hash_file(parent / "ld-curriculum-manifest.json")
    latest = lock["checkpoints"][str(seed)]
    assert hash_file(parent / f"ld-curriculum-{seed}.json") == latest["receipt"]
    path = work / "ld-phase-coverage-inputs.npz"
    assert hash_file(path) == lock["input_sha256"]
    with np.load(path, allow_pickle=False) as data:
        frames = {k: data[k] for k in data.files}
    assert {k: stable_digest(v) for k, v in frames.items()} == lock["cell_sha256"]
    device = torch.device("cuda")
    results = {}
    with torch.inference_mode():
        for arm, mode in product(ARMS, MODES):
            label = f"{arm}-{mode}"
            model = construct(seed, arm, device)
            model.position = TranslatedSinusoid(model.config.d_model, minimum=-768, maximum=1024).to(device)
            model.eval()
            artifact = parent / "snapshots" / f"{seed}-{label}" / f"{FINAL}.pt"
            assert hash_file(artifact) == latest["arms"][label]
            model.load_state_dict(torch.load(artifact, map_location="cpu", weights_only=True)["model"])
            cells = {}
            for w in WIDTHS:
                ordinary = frames[f"ordinary-{w}"]
                paired = frames[f"causal-{w}"]
                p = last_posterior(ordinary, STATES)
                a, b, c = (last_posterior(paired[:, j], STATES) for j in range(3))
                assert np.array_equal(a, b)
                oracle_response = np.log(c) - np.log(a)
                norm = (oracle_response ** 2).sum(axis=1)
                obs = {}
                for anchor in ANCHORS:
                    model.position.offset = 0 if anchor == "native" else int(anchor) - (w - 1)
                    raw = scores(model, ordinary)
                    quads = scores(model, paired.reshape(-1, w)).reshape(ROWS, 3, STATES)
                    x, y, z = quads.transpose(1, 0, 2)
                    d = z - x
                    obs[anchor] = {
                        "ordinary_kl": (p * (np.log(p) - raw)).sum(axis=-1).tolist(),
                        "same_counts_js": js(np.exp(x), np.exp(y)).tolist(),
                        "count_projection": ((d * oracle_response).sum(axis=1) / norm).tolist(),
                        "count_cosine": ((d * oracle_response).sum(axis=1)
                                         / np.sqrt(norm * (d**2).sum(axis=1)).clip(min=1e-12)).tolist(),
                    }
                cells[str(w)] = obs
            results[label] = cells
    write_json(work / f"ld-phase-coverage-{seed}.json", {
        "protocol": PROTOCOL, "source_sha256": lock["source_sha256"], "manifest_sha256": hash_file(record),
        "seed": seed, "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "results": results,
    })


def summary(work, output):
    path = work / "ld-phase-coverage-manifest.json"
    lock = read(path)
    assert lock["source_sha256"] == hash_file(Path(__file__)) and lock["protocol"] == PROTOCOL
    pins = {path.stem: hash_file(path)}
    data = []
    for seed in SEEDS:
        f = work / f"ld-phase-coverage-{seed}.json"
        r = read(f)
        assert r["seed"] == seed and r["protocol"] == PROTOCOL and r["source_sha256"] == lock["source_sha256"]
        assert r["manifest_sha256"] == hash_file(path)
        pins[f.stem] = hash_file(f)
        data.append(r["results"])
    indices = np.random.default_rng(PANEL).integers(ROWS, size=(10000, ROWS))

    def estimate(x):
        assert x.shape == (len(SEEDS), ROWS) and np.isfinite(x).all()
        return {"mean": float(x.mean()), "by_seed": x.mean(axis=1).tolist(),
                "paired95": np.quantile(x.mean(axis=0)[indices].mean(axis=1), (.025, .975)).tolist()}

    table = {}
    for width, arm, anchor in product(map(str, WIDTHS), ARMS, ANCHORS):
        def pull(mode, phase, key):
            return np.asarray([r[f"{arm}-{mode}"][width][phase][key] for r in data])
        cell = {}
        for mode in MODES:
            fields = {key: estimate(pull(mode, anchor, key)) for key in
                      ("ordinary_kl", "same_counts_js", "count_projection", "count_cosine")}
            fields["improvement_vs_native"] = estimate(pull(mode, "native", "ordinary_kl") - pull(mode, anchor, "ordinary_kl"))
            fields["count_gate"] = (fields["same_counts_js"]["paired95"][1] <= .01
                                    and .75 <= fields["count_projection"]["mean"] <= 1.25
                                    and fields["count_cosine"]["mean"] >= .6)
            cell[mode] = fields
        aligned_gap = pull("mixed", anchor, "ordinary_kl") - pull("short", anchor, "ordinary_kl")
        native_gap = pull("mixed", "native", "ordinary_kl") - pull("short", "native", "ordinary_kl")
        cell["mixed_minus_short"] = estimate(aligned_gap)
        cell["recovered_gap"] = estimate(native_gap - aligned_gap)
        table.setdefault(arm, {}).setdefault(width, {})[anchor] = cell
    gates = {}
    for arm in ARMS:
        p = table[arm][str(lock["primary_width"])][lock["primary_mode"]]
        g = p["recovered_gap"]
        gates[arm] = (g["mean"] >= RESCUE_MIN and g["paired95"][0] > 0
                      and sum(x > 0 for x in g["by_seed"]) >= 2)
    write_json(output, {"protocol": PROTOCOL, "raw_sha256": pins, "gates": gates, "results": table})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", "run", "summary"))
    p.add_argument("work", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS)
    a = p.parse_args()
    torch.set_float32_matmul_precision("highest")
    if a.phase == "freeze":
        freeze(a.work, a.target)
    elif a.phase == "run":
        torch.use_deterministic_algorithms(True)
        run(a.work, a.target, a.seed)
    else:
        summary(a.work, a.target)
