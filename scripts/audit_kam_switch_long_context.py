#!/usr/bin/env python3
"""Confirm the matched bank comparison at a predeclared longer horizon."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch

from audit_kam_markov_recency import scores
from audit_kam_matched_switch_adapters import COUNT, MODES, attach, symbol_hash
from kam.data.markov_switching import draw
from kam.transformer.positional_controls import TranslatedSinusoid
from kam_learning_dynamics_markov import STATES, construct, hash_file
from kam_markov_switch_adaptation import (
    AGES, DEFAULT_LR, GPU, PRIOR, RETENTION, SEEDS, TARGETS, UPDATES, data_paths, digest, training_parameters,
)
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld12-switch-long-context-confirmation-v1"
PANELS = {"registered": (581101, .5, 32, 96), "late": (581107, .5, 64, 144),
          "prior-shift": (581123, .2, 32, 96)}
WIDTHS = (128, 256, 384, 512)
ORIGINS = ("native", "phase-128")
N = 640
MIN_GAIN = .02


def cohort(name):
    seed, alpha, a, b = PANELS[name]
    return draw(seed, N, max(WIDTHS), STATES, alpha, tuple(range(a, b + 1)), RETENTION)


def freeze(work, adapted, comparison, parent):
    old = comparison/"matched-switch-adapters-manifest.json"
    prior = adapted/"ld-switch-adapt-manifest.json"
    original = parent/"ld-curriculum-manifest.json"
    m, a = read(old), read(prior)
    assert m["teacher_manifest_sha256"] == hash_file(prior) and a["parent_sha256"] == hash_file(original)
    reserved = {x for frame in m["test_panels"].values() for x in frame["matrix_ids"]}
    reserved |= {x for frame in a["registered"].values() for x in frame["identities"]}
    trials = {}
    for key in PANELS:
        s = cohort(key)
        ids = s.identities()
        assert len(set(ids)) == N and not set(ids) & reserved
        reserved.update(ids)
        trials[key] = {"matrices": ids, "symbols_sha256": symbol_hash(s.symbols)}
    write_json(work/"switch-long-manifest.json", {"protocol": PROTOCOL, "source_sha256": hash_file(Path(__file__)),
               "matched_manifest_sha256": hash_file(old), "teacher_manifest_sha256": hash_file(prior),
               "curriculum_sha256": hash_file(original), "data_pins": m["tensors"], "panels": trials,
               "cases": N, "widths": WIDTHS, "positions": ORIGINS,
               "primary": {"cohort": "registered", "width": 256, "positions": "phase-128", "minimum": MIN_GAIN}})


def run(work, adapted, comparison, parent, seed):
    f = work/"switch-long-manifest.json"
    m = read(f)
    assert m["protocol"] == PROTOCOL and m["source_sha256"] == hash_file(Path(__file__))
    assert m["matched_manifest_sha256"] == hash_file(comparison/"matched-switch-adapters-manifest.json")
    assert m["teacher_manifest_sha256"] == hash_file(adapted/"ld-switch-adapt-manifest.json")
    assert m["curriculum_sha256"] == hash_file(parent/"ld-curriculum-manifest.json")
    assert torch.cuda.get_device_name() == GPU
    locks = m["data_pins"][str(seed)]
    tc = adapted/f"ld-switch-adapt-teacher-{seed}.json"
    assert hash_file(tc) == locks["id"]
    input_paths = data_paths(adapted, seed)
    assert {name: digest(p) for name, p in input_paths.items()} == locks["inputs"]
    device = torch.device("cuda")
    tensors = {name: torch.as_tensor(np.load(path, allow_pickle=False), device=device)
               for name, path in input_paths.items()}
    tensors["tokens"] = tensors["tokens"].long()
    tensors["offsets"] = tensors["offsets"].long()
    data = {}
    for name in PANELS:
        q = cohort(name)
        assert list(q.identities()) == m["panels"][name]["matrices"]
        assert symbol_hash(q.symbols) == m["panels"][name]["symbols_sha256"]
        data[name] = q, q.active_probabilities()
    r = {}

    def evaluate(model):
        measured = {}
        model.eval()
        with torch.inference_mode():
            for region, (q, truth) in data.items():
                for width, phase in product(WIDTHS, ORIGINS):
                    model.position.offset = 0 if phase == "native" else 128 - (width - 1)
                    logprob = scores(model, q.symbols[:, :width])
                    e = -(truth[:, width - 1] * logprob).sum(axis=1)
                    measured.setdefault(region, {}).setdefault(str(width), {})[phase] = e.tolist()
        return measured

    for mode in MODES:
        arm = "K1" if mode == "bank" else "T0"
        path = parent/"snapshots"/f"{seed}-{arm}-mixed"/f"{AGES}.pt"
        assert hash_file(path) == locks["weights"][arm]
        model = construct(seed, arm, device)
        model.position = TranslatedSinusoid(model.config.d_model, minimum=-768, maximum=1024).to(device)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
        if mode != "bank":
            attach(model, seed, mode, device)
        active, frozen = training_parameters(model, "bank")
        assert sum(p.numel() for p in active) == COUNT
        baseline = evaluate(model)
        opt = torch.optim.AdamW(active, lr=DEFAULT_LR, weight_decay=.01, fused=True)
        model.train()
        for i in range(UPDATES[-1]):
            opt.zero_grad(set_to_none=True)
            model.position.offset = tensors["offsets"][i]
            logp = model(tensors["tokens"][i])[:, -TARGETS:].log_softmax(-1)
            loss = -(tensors["posterior"][i] * logp).sum(dim=-1).mean()
            loss.backward()
            opt.step()
        assert all(torch.equal(dict(model.named_parameters())[name], old) for name, old in frozen.items())
        r[mode] = {"baseline": baseline, "trained": evaluate(model), "stored": sum(p.numel() for p in model.parameters())}
    assert len({cell["stored"] for cell in r.values()}) == 1
    write_json(work/f"switch-long-{seed}.json", {"protocol": PROTOCOL, "manifest_sha256": hash_file(f),
               "seed": seed, "device": GPU, "results": r})


def summary(work, output):
    f = work/"switch-long-manifest.json"
    m = read(f)
    assert m["protocol"] == PROTOCOL and m["source_sha256"] == hash_file(Path(__file__))
    raw = {f.stem: hash_file(f)}
    rows = []
    for seed in SEEDS:
        path = work/f"switch-long-{seed}.json"
        r = read(path)
        assert (r["seed"], r["protocol"], r["manifest_sha256"]) == (seed, PROTOCOL, hash_file(f))
        raw[path.stem] = hash_file(path)
        rows.append(r["results"])
    draws = np.random.default_rng(581131).integers(N, size=(10000, N))

    def metric(x):
        assert x.shape == (len(SEEDS), N) and np.isfinite(x).all()
        return {"mean": float(x.mean()), "by_seed": x.mean(axis=1).tolist(),
                "paired95": np.quantile(x.mean(axis=0)[draws].mean(axis=1), (.025, .975)).tolist()}

    report = {}
    for cohort, width, phase in product(PANELS, map(str, WIDTHS), ORIGINS):
        x = {mode: np.asarray([r[mode]["trained"][cohort][width][phase] for r in rows]) for mode in MODES}
        b = {mode: np.asarray([r[mode]["baseline"][cohort][width][phase] for r in rows]) for mode in MODES}
        report.setdefault(cohort, {}).setdefault(width, {})[phase] = {
            "arms": {mode: {"nll": metric(x[mode]), "gain_from_stationary": metric(b[mode]-x[mode])} for mode in MODES},
            "bank_minus_silu": metric(x["bank"]-x["silu"]), "bank_minus_linear": metric(x["bank"]-x["linear"])}
    p = report["registered"]["256"]["phase-128"]["bank_minus_silu"]
    gate = p["mean"] <= -MIN_GAIN and p["paired95"][1] < 0 and sum(x < 0 for x in p["by_seed"]) >= 2
    write_json(output, {"protocol": PROTOCOL, "raw_sha256": raw, "primary_gate": gate, "results": report})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", "run", "summary"))
    p.add_argument("work", type=Path)
    p.add_argument("--adapted", type=Path)
    p.add_argument("--comparison", type=Path)
    p.add_argument("--parent", type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.phase == "freeze":
        freeze(a.work, a.adapted, a.comparison, a.parent)
    elif a.phase == "run":
        run(a.work, a.adapted, a.comparison, a.parent, a.seed)
    else:
        summary(a.work, a.output)
