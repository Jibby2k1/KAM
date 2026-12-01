#!/usr/bin/env python3
"""Test added history supervision with identical labeled absolute phases."""

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import kam_markov_relative_position

from kam.data.markov_induction import episodes, posterior_predictive
from kam.transformer import positional_controls
from kam.transformer.positional_controls import TranslatedSinusoid
from kam_learning_dynamics_markov import BATCH, STATES, construct, hash_file, optimizer, save, synchronize
from kam_markov_relative_position import PRIOR, comparisons
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld04-ld11-phase-matched-history-v1"
SEEDS = (574081, 574121, 574127)
COHORTS = {"validation": .5, "test": .5, "shifted-test": .1}
ARMS = ("T0", "K1")
MODES = ("short", "mixed")
WIDTHS = (64, 128, 256, 384, 512)
AGES = (0, 256, 1024, 2048, 4096, 8192)
N = 256
CONTEXT = 128
LABELS = 64
VALIDATION_SEED = 574133


def cohort(split):
    concentration = COHORTS[split]
    material = episodes(split=split, seed=VALIDATION_SEED, batch=0, rows=N, states=STATES,
                        width=max(WIDTHS), concentration=concentration)
    return material, posterior_predictive(material.symbols[:, :-1], np.full((STATES, STATES), concentration))


def design(mode, phase, late):
    """Pair the labeled absolute phase and retain the longer prefix on half of each batch."""
    if mode not in MODES or phase.shape != late.shape:
        raise ValueError("Invalid curriculum mode or phase plan")
    advance = LABELS * late if mode == "mixed" else np.zeros_like(phase)
    return phase - advance, advance + np.arange(LABELS)[None, :]


def fixtures():
    phase = np.array([[-128], [0], [128], [1]], dtype=np.int64)
    late = np.array([[True], [False], [True], [False]])
    shift, index = design("short", phase, late)
    extra, position = design("mixed", phase, late)
    assert (shift + index == extra + position).all()
    assert ((position[:, 0] == LABELS) == late[:, 0]).all()
    assert position.min() == 0 and position.max() == CONTEXT - 1
    return True


def freeze(work):
    fixed = {split: list(cohort(split)[0].matrix_ids()) for split in COHORTS}
    assert len(set(sum(fixed.values(), []))) == N * len(COHORTS)
    write_json(work / "ld-curriculum-manifest.json", {
        "protocol": PROTOCOL, "source_sha256": hash_file(Path(__file__)),
        "positional_sha256": hash_file(Path(positional_controls.__file__)), "cohorts": fixed,
        "original_comparison_sha256": hash_file(Path(kam_markov_relative_position.__file__)),
        "seeds": SEEDS, "context": CONTEXT, "loss_targets_per_step": BATCH * LABELS,
        "common_scored_targets": AGES[-1] * BATCH * LABELS, "test_widths": WIDTHS, "ages": AGES,
        "absolute_draw_range": [-128, 128], "extension_positions_in_mixed": LABELS,
        "primary_width": 256, "primary_age": 4096, "primary_delta": -.02, "short_regression_cap": .01,
        "fixture_passed": fixtures(),
    })


def run(work, seed):
    f = work / "ld-curriculum-manifest.json"
    lock = read(f)
    assert lock["protocol"] == PROTOCOL and lock["source_sha256"] == hash_file(Path(__file__))
    assert lock["positional_sha256"] == hash_file(Path(positional_controls.__file__))
    assert lock["original_comparison_sha256"] == hash_file(Path(kam_markov_relative_position.__file__))
    assert fixtures()
    sets = {name: cohort(name) for name in COHORTS}
    assert all(list(v[0].matrix_ids()) == lock["cohorts"][k] for k, v in sets.items())
    forbidden = set(sum(lock["cohorts"].values(), []))
    device = torch.device("cuda")
    rows = torch.arange(BATCH, device=device)[:, None]
    outcome = {}
    for arm, mode in product(ARMS, MODES):
        key = f"{arm}-{mode}"
        folder = work / "snapshots" / f"{seed}-{key}"
        folder.mkdir(parents=True, exist_ok=True)
        model = construct(seed, arm, device)
        model.position = TranslatedSinusoid(model.config.d_model, minimum=-256, maximum=1024).to(device)
        adam = optimizer(model, device)
        data_hash, phase_hash = sha256(), sha256()
        bank = set()
        rng = np.random.default_rng(seed + 89_107)
        setup_time, model_time = 0., 0.
        trace = {}
        torch.cuda.reset_peak_memory_stats()
        for step in range(AGES[-1] + 1):
            if step:
                begin = perf_counter()
                batch = episodes(split="train", seed=seed, batch=step - 1, rows=BATCH, states=STATES,
                                 width=CONTEXT, concentration=.5)
                new = set(batch.matrix_ids())
                assert len(new) == BATCH and not new & (bank | forbidden)
                bank.update(new)
                data_hash.update(batch.symbols.astype("<i8", copy=False).tobytes())
                phase = rng.integers(-128, 129, size=(BATCH, 1), dtype=np.int64)
                late = ((np.arange(BATCH)[:, None] + step) % 2).astype(bool)
                origin, selected = design(mode, phase, late)
                phase_hash.update((origin + selected).astype("<i8", copy=False).tobytes())
                assert (origin + selected == phase + np.arange(LABELS)).all()
                model.position.offset = torch.as_tensor(origin, device=device)
                tokens = torch.as_tensor(batch.symbols[:, :-1], device=device)
                locations = torch.as_tensor(selected, device=device)
                p = posterior_predictive(batch.symbols[:, :-1], PRIOR)
                p = p[np.arange(BATCH)[:, None], selected]
                teacher = torch.as_tensor(p, dtype=torch.float32, device=device)
                synchronize(device)
                setup_time += perf_counter() - begin
                begin = perf_counter()
                model.train()
                adam.zero_grad(set_to_none=True)
                prediction = model(tokens)[rows, locations].log_softmax(-1)
                loss = -(teacher * prediction).sum(dim=-1).mean()
                loss.backward()
                adam.step()
                synchronize(device)
                model_time += perf_counter() - begin
            if step in AGES:
                valid = comparisons(model, "jitter", sets["validation"], WIDTHS)
                point = {"validation": {width: float(np.mean(cell["oracle_kl"])) for width, cell in valid.items()},
                         "snapshot_sha256": save(folder, f"{step}.pt", model, adam, step)}
                if step in (4096, AGES[-1]):
                    point["sealed"] = {name: comparisons(model, "jitter", sets[name], WIDTHS, shift=True)
                                       for name in ("test", "shifted-test")}
                trace[str(step)] = point
        outcome[key] = {"trace": trace, "data_sha256": data_hash.hexdigest(),
                        "labeled_absolute_phases_sha256": phase_hash.hexdigest(), "seconds_model": model_time,
                        "seconds_construction": setup_time, "peak_bytes": torch.cuda.max_memory_allocated()}
        print(seed, key, model_time, setup_time, flush=True)
    for key in ("data_sha256", "labeled_absolute_phases_sha256"):
        assert len({v[key] for v in outcome.values()}) == 1
    write_json(work / f"ld-curriculum-{seed}.json", {"protocol": PROTOCOL, "manifest_sha256": hash_file(f),
               "source_sha256": lock["source_sha256"], "seed": seed, "gpu": torch.cuda.get_device_name(),
               "torch": str(torch.__version__), "outcomes": outcome})


def summary(work, output):
    f = work / "ld-curriculum-manifest.json"
    lock = read(f)
    assert lock["protocol"] == PROTOCOL and lock["source_sha256"] == hash_file(Path(__file__))
    pins = {f.stem: hash_file(f)}
    data = []
    for seed in SEEDS:
        path = work / f"ld-curriculum-{seed}.json"
        r = read(path)
        assert r["protocol"] == PROTOCOL and r["source_sha256"] == lock["source_sha256"]
        assert r["seed"] == seed and r["manifest_sha256"] == hash_file(f)
        for field in ("data_sha256", "labeled_absolute_phases_sha256"):
            assert len({v[field] for v in r["outcomes"].values()}) == 1
        pins[path.stem] = hash_file(path)
        data.append(r)
    indices = np.random.default_rng(VALIDATION_SEED).integers(N, size=(10000, N))

    def estimate(values):
        assert values.shape == (len(SEEDS), N) and np.isfinite(values).all()
        return {"mean": float(values.mean()), "by_seed": values.mean(axis=1).tolist(),
                "paired95": np.quantile(values.mean(axis=0)[indices].mean(axis=1), (.025, .975)).tolist()}

    table = {}
    for arm, age, label, width in product(ARMS, ("4096", str(AGES[-1])), ("test", "shifted-test"), map(str, WIDTHS)):
        def scores(mode, field):
            return np.asarray([r["outcomes"][f"{arm}-{mode}"]["trace"][age]["sealed"][label][width][field] for r in data])
        control, intervention = (scores(k, "oracle_kl") for k in MODES)
        shifted = [scores(k, "offset128_kl") for k in MODES]
        table.setdefault(arm, {}).setdefault(age, {}).setdefault(label, {})[width] = {
            "short": estimate(control), "mixed": estimate(intervention), "mixed_minus_short": estimate(intervention - control),
            "offset128_mixed_minus_short": estimate(shifted[1] - shifted[0])}
    gates = {}
    for arm in ARMS:
        values = table[arm][str(lock["primary_age"])]["test"]
        a = values[str(lock["primary_width"])]["mixed_minus_short"]
        b = values["64"]["mixed_minus_short"]
        gates[arm] = (a["mean"] <= lock["primary_delta"] and a["paired95"][1] < 0
                      and sum(x < 0 for x in a["by_seed"]) >= 2 and b["paired95"][1] <= lock["short_regression_cap"])
    write_json(output, {"protocol": PROTOCOL, "raw_sha256": pins, "gates": gates, "results": table,
               "profiles": {str(r["seed"]): {k: {field: v[field] for field in
                            ("seconds_model", "seconds_construction", "peak_bytes")} for k, v in r["outcomes"].items()}
                            for r in data}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "fixture", "run", "summary"))
    parser.add_argument("work", type=Path)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    if args.phase == "freeze":
        freeze(args.work)
    elif args.phase == "fixture":
        print(fixtures())
    elif args.phase == "run":
        torch.use_deterministic_algorithms(True)
        run(args.work, args.seed)
    else:
        summary(args.work, args.output)
