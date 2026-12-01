#!/usr/bin/env python3
"""Fit stationary readers to hidden-switch supervision at equal exposure."""

import argparse
from hashlib import file_digest, sha256
from itertools import product
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from kam.data import markov_switching
from kam.data.markov_switching import draw, weighted_switch_predictive
from kam_learning_dynamics_markov import STATES, construct, hash_file
from kam_markov_phase_matched_curriculum import SEEDS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld12-switch-adaptation-v1"
CONTEXTS = (64, 128, 192, 256)
FIT_WIDTH = 128
BATCH = 32
UPDATES = (0, 128, 512, 1024, 2048)
TARGETS = 64
AGES = 4096
PRIOR = .5
SWITCHES = tuple(range(32, 97))
RETENTION = .25
GPU = "NVIDIA L4"
POLICIES = {"T0": ("readout", "full"), "K1": ("readout", "bank", "full")}
TEST = {
    "dev": (578111, 256, .5, 32, 96),
    "test": (578113, 512, .5, 32, 96),
    "late": (578117, 512, .5, 64, 144),
}
DEFAULT_LR = .0003


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def cohort(name):
    seed, count, alpha, low, high = TEST[name]
    return draw(seed, count, max(CONTEXTS), STATES, alpha, tuple(range(low, high + 1)), RETENTION)


def freeze(work, parent):
    file = parent / "ld-curriculum-manifest.json"
    parent_plan = read(file)
    reserved = set(sum(parent_plan["cohorts"].values(), []))
    controls = {}
    for label in TEST:
        batch = cohort(label)
        ids = batch.identities()
        assert len(set(ids)) == TEST[label][1] and not reserved.intersection(ids)
        reserved.update(ids)
        controls[label] = {"identities": ids, "symbols_sha256": sha256(batch.symbols.astype("<i8").tobytes()).hexdigest()}
    pins = {}
    for seed in SEEDS:
        f = parent / f"ld-curriculum-{seed}.json"
        r = read(f)
        assert r["manifest_sha256"] == hash_file(file)
        pins[str(seed)] = {"receipt": hash_file(f), "checkpoint": {
            arm: r["outcomes"][f"{arm}-mixed"]["trace"][str(AGES)]["snapshot_sha256"] for arm in POLICIES}}
    write_json(work / "ld-switch-adapt-manifest.json", {"protocol": PROTOCOL, "source_sha256": hash_file(Path(__file__)),
              "generator_sha256": hash_file(Path(markov_switching.__file__)), "parent_sha256": hash_file(file),
              "registered": controls, "pins": pins, "policies": POLICIES, "fit_width": FIT_WIDTH,
              "train_labels": UPDATES[-1] * BATCH * TARGETS, "checkpoints": UPDATES,
              "primary_width": 128, "primary_age": 2048, "fit_lr": DEFAULT_LR,
              "minimum_loss_reduction": .02, "minimum_full_gain_fraction": .5})


def plan(work):
    path = work / "ld-switch-adapt-manifest.json"
    lock = read(path)
    assert lock["protocol"] == PROTOCOL and lock["source_sha256"] == hash_file(Path(__file__))
    assert lock["generator_sha256"] == hash_file(Path(markov_switching.__file__))
    return path, lock


def data_paths(work, seed):
    location = Path(os.environ.get("KAM_ADAPT_TEACHER_ROOT", work))
    return {k: location / f"ld-switch-adapt-{seed}-{k}.npy" for k in ("tokens", "posterior", "offsets")}


def prepare(work, seed):
    file, lock = plan(work)
    names = data_paths(work, seed)
    phases = np.random.default_rng(seed + 681223)
    reserved = set(k for ids in lock["registered"].values() for k in ids["identities"])
    files = {}
    geometry = {"tokens": (np.uint8, (UPDATES[-1], BATCH, FIT_WIDTH)),
                "posterior": (np.float32, (UPDATES[-1], BATCH, TARGETS, STATES)),
                "offsets": (np.int16, (UPDATES[-1], BATCH, 1))}
    for name in names.values():
        name.parent.mkdir(parents=True, exist_ok=True)
    for key, (dt, shape) in geometry.items():
        files[key] = np.empty(shape, dtype=dt)
    started = perf_counter()
    for step in range(UPDATES[-1]):
        batch = draw((seed << 16) + step, BATCH, FIT_WIDTH, STATES, PRIOR, SWITCHES, RETENTION)
        ids = set(batch.identities())
        assert len(ids) == BATCH and not ids & reserved
        reserved.update(ids)
        x = batch.symbols[:, :-1]
        probs, _ = weighted_switch_predictive(x, STATES, PRIOR, SWITCHES, RETENTION)
        files["tokens"][step] = x
        files["posterior"][step] = probs[:, -TARGETS:]
        files["offsets"][step] = phases.integers(-128, 129, size=(BATCH, 1))
    for key, destination in names.items():
        temporary = destination.with_suffix(".pending")
        with temporary.open("wb") as stream:
            np.save(stream, files[key], allow_pickle=False)
            stream.flush()
        temporary.replace(destination)
    write_json(work / f"ld-switch-adapt-teacher-{seed}.json", {"protocol": PROTOCOL, "manifest_sha256": hash_file(file),
              "seed": seed, "outcome_sha256": {k: digest(v) for k, v in names.items()}, "construction_seconds": perf_counter() - started,
              "arrays": geometry_to_json(geometry)})


def geometry_to_json(spec):
    return {k: {"dtype": np.dtype(dtype).name, "shape": list(shape)} for k, (dtype, shape) in spec.items()}


def training_parameters(model, mode):
    named = dict(model.named_parameters())
    for name, p in named.items():
        allowed = mode == "full" or (mode == "readout" and name.startswith("lm_head.")) or (
            mode == "bank" and name.startswith("memory_layers."))
        p.requires_grad_(allowed)
    selected = [p for p in named.values() if p.requires_grad]
    assert selected and not model.config.tie_embeddings
    return selected, {name: p.detach().clone() for name, p in named.items() if not p.requires_grad}


def run(work, parent, seed):
    import torch

    from audit_kam_markov_recency import scores
    from kam.transformer.positional_controls import TranslatedSinusoid

    file, lock = plan(work)
    names = data_paths(work, seed)
    teacher_f = work / f"ld-switch-adapt-teacher-{seed}.json"
    manifest = read(teacher_f)
    assert manifest["manifest_sha256"] == hash_file(file) and manifest["seed"] == seed
    assert manifest["outcome_sha256"] == {k: digest(v) for k, v in names.items()}
    assert torch.cuda.get_device_name() == GPU
    device = torch.device("cuda")
    training = {k: torch.tensor(np.load(name, allow_pickle=False), device=device) for k, name in names.items()}
    training["tokens"] = training["tokens"].long()
    training["offsets"] = training["offsets"].long()
    transferred = sum(x.numel() * x.element_size() for x in training.values())
    pin = lock["pins"][str(seed)]
    assert hash_file(parent / "ld-curriculum-manifest.json") == lock["parent_sha256"]
    assert hash_file(parent / f"ld-curriculum-{seed}.json") == pin["receipt"]
    ready = {}
    for label in TEST:
        frozen = cohort(label)
        x = frozen.symbols[:, :-1]
        expected_input = lock["registered"][label]
        assert tuple(expected_input["identities"]) == frozen.identities()
        assert expected_input["symbols_sha256"] == sha256(frozen.symbols.astype("<i8").tobytes()).hexdigest()
        p, _ = weighted_switch_predictive(x, STATES, PRIOR, SWITCHES, RETENTION)
        ready[label] = (frozen, p)
    results = {}
    for arm, modes in POLICIES.items():
        p = parent / "snapshots" / f"{seed}-{arm}-mixed" / f"{AGES}.pt"
        assert hash_file(p) == pin["checkpoint"][arm]
        ref = torch.load(p, map_location="cpu", weights_only=True)["model"]
        for mode in modes:
            model = construct(seed, arm, device)
            model.position = TranslatedSinusoid(model.config.d_model, minimum=-256, maximum=1024).to(device)
            model.load_state_dict(ref)
            active, fixed = training_parameters(model, mode)
            adam = torch.optim.AdamW(active, lr=DEFAULT_LR, weight_decay=.01, fused=True)
            outcomes = {}
            seconds = 0.
            segment = perf_counter()
            for step in range(UPDATES[-1] + 1):
                if step:
                    model.train()
                    x = training["tokens"][step - 1]
                    y = training["posterior"][step - 1]
                    model.position.offset = training["offsets"][step - 1]
                    adam.zero_grad(set_to_none=True)
                    logits = model(x)[:, -TARGETS:].log_softmax(-1)
                    loss = -(y * logits).sum(dim=-1).mean()
                    loss.backward()
                    adam.step()
                if step not in UPDATES:
                    continue
                if step:
                    torch.cuda.synchronize()
                    seconds += perf_counter() - segment
                model.eval()
                papers = {}
                with torch.inference_mode():
                    for split in (("dev", "test", "late") if step in (0, UPDATES[-1]) else ("dev",)):
                        data, target = ready[split]
                        papers[split] = {}
                        for width in CONTEXTS:
                            model.position.offset = 0 if width <= 128 else 128 - (width - 1)
                            log_q = scores(model, data.symbols[:, :width])
                            q = target[:, width - 1]
                            oracle = (q * (np.log(q) - log_q)).sum(axis=1)
                            expected = -(data.active_probabilities()[:, width - 1] * log_q).sum(axis=1)
                            panel = {"oracle_kl": oracle.tolist(), "expected_nll": expected.tolist(),
                                     "retained": np.flatnonzero(data.switch_step < 0).tolist()}
                            papers[split][str(width)] = panel
                outcomes[str(step)] = papers
                segment = perf_counter()
            assert all(torch.equal(dict(model.named_parameters())[name], param) for name, param in fixed.items())
            results[f"{arm}-{mode}"] = {"trace": outcomes, "training_seconds_with_dispatch": seconds,
                                      "trainable": sum(p.numel() for p in active)}
            print(seed, arm, mode, seconds, flush=True)
    for arm, modes in POLICIES.items():
        assert results[f"{arm}-{modes[0]}"]["trace"]["0"] == results[f"{arm}-{modes[-1]}"]["trace"]["0"]
    write_json(work / f"ld-switch-adapt-{seed}.json", {"protocol": PROTOCOL, "manifest_sha256": hash_file(file),
              "teacher_sha256": hash_file(teacher_f), "cached_teacher_device_bytes": transferred, "seed": seed, "gpu": GPU, "torch": str(torch.__version__), "results": results})


def summary(work, output):
    f, lock = plan(work)
    signed = {f.stem: hash_file(f)}
    rows = {}
    for seed in SEEDS:
        path = work / f"ld-switch-adapt-{seed}.json"
        teacher = work / f"ld-switch-adapt-teacher-{seed}.json"
        r = read(path)
        assert r["seed"] == seed and r["manifest_sha256"] == hash_file(f) and r["protocol"] == PROTOCOL
        assert r["teacher_sha256"] == hash_file(teacher)
        rows[seed] = r["results"]
        for p in (path, teacher):
            signed[p.stem] = hash_file(p)
    table = {}
    sizes = {name: spec[1] for name, spec in TEST.items()}
    for split, width in product(("test", "late"), map(str, CONTEXTS)):
        rng = np.random.default_rng(578129)
        samples = rng.integers(sizes[split], size=(10000, sizes[split]))
        def estimate(cases):
            assert cases.shape == (len(SEEDS), sizes[split]) and np.isfinite(cases).all()
            return {"mean": float(cases.mean()), "by_seed": cases.mean(axis=1).tolist(),
                    "paired95": np.quantile(cases.mean(axis=0)[samples].mean(axis=1), (.025, .975)).tolist()}
        def pull(key, age, label):
            return np.asarray([r[key]["trace"][str(age)][split][width][label] for r in rows.values()])
        data = {}
        for arm, modes in POLICIES.items():
            pre = pull(f"{arm}-full", 0, "expected_nll")
            full = pre - pull(f"{arm}-full", lock["primary_age"], "expected_nll")
            data[f"{arm}-frozen"] = {"teacher_kl": estimate(pull(f"{arm}-full", 0, "oracle_kl")), "expected_nll": estimate(pre)}
            for mode in modes:
                name = f"{arm}-{mode}"
                observed = pull(name, lock["primary_age"], "expected_nll")
                delta = pre - observed
                data[name] = {"teacher_kl": estimate(pull(name, lock["primary_age"], "oracle_kl")),
                              "expected_nll": estimate(observed), "gain": estimate(delta),
                              "fraction_of_full_gain": float(delta.mean() / full.mean()) if full.mean() != 0. else None,
                              "trainable": [r[name]["trainable"] for r in rows.values()]}
        table.setdefault(split, {})[width] = data
    primary = table["test"]["128"]["K1-bank"]
    gate = (primary["gain"]["mean"] >= lock["minimum_loss_reduction"] and primary["gain"]["paired95"][0] > 0
            and sum(q > 0 for q in primary["gain"]["by_seed"]) >= 2 and primary["fraction_of_full_gain"] is not None
            and primary["fraction_of_full_gain"] >= lock["minimum_full_gain_fraction"])
    write_json(output, {"protocol": PROTOCOL, "raw_sha256": signed, "primary_bank_gate": gate, "results": table})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "prepare", "run", "summary"))
    parser.add_argument("work", type=Path)
    parser.add_argument("target", type=Path, nargs="?")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    a = parser.parse_args()
    if a.phase == "freeze":
        freeze(a.work, a.target)
    elif a.phase == "prepare":
        prepare(a.work, a.seed)
    elif a.phase == "run":
        run(a.work, a.target, a.seed)
    else:
        summary(a.work, a.target)
