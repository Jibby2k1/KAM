#!/usr/bin/env python3
"""Factor unordered training coverage from reversed-order exposure."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from kam_modular_addition_dynamics import AGES, PRIME, digest, fixture, graph_step, panels, read, write

PROTOCOL = "kam-ld03-modular-coverage-orientation-v1"
SEEDS = (578503, 578507, 578519)
CONDITIONS = (
    ("low", "repeat", "T0"), ("low", "reverse", "T0"),
    ("high", "repeat", "T0"), ("high", "reverse", "T0"),
    ("high", "reverse", "T1"), ("high", "reverse", "K1"),
)
L4 = "NVIDIA L4"


def identity(x):
    a, b = x[:, 0], x[:, 1]
    return np.minimum(a, b) * PRIME + np.maximum(a, b)


def construction(seed, level):
    x, y, original = panels(seed, "ordered")
    codes = identity(x)
    labels = np.unique(codes)
    m = int(original.sum())
    rng = np.random.default_rng(seed + 17299)
    group_order = rng.permutation(labels)
    high_size = len(np.unique(codes[original]))
    size = int(.3 * len(labels)) if level == "low" else high_size
    keep = group_order[:size]
    first, second = keep // PRIME, keep % PRIME
    mirror = rng.integers(2, size=len(keep)).astype(bool)
    chosen = np.where(mirror, second * PRIME + first, first * PRIME + second)
    turned = np.where(mirror, first * PRIME + second, second * PRIME + first)
    off = rng.permutation(np.flatnonzero(first != second))
    diag = rng.permutation(np.flatnonzero(first == second))
    duplicates = np.append(off, diag)[:m - size]
    assert len(np.unique(duplicates)) == m - size
    repeat = np.append(chosen, chosen[duplicates])
    reverse = np.append(chosen, turned[duplicates])
    unseen = ~np.isin(codes, group_order[:high_size])
    order = rng.permutation(m)
    repeat, reverse = repeat[order], reverse[order]
    assert len(repeat) == len(reverse) == m and np.array_equal(codes[repeat], codes[reverse])
    assert np.array_equal(y[repeat], y[reverse])
    assert np.array_equal(unseen.reshape(PRIME, PRIME), unseen.reshape(PRIME, PRIME).T)
    assert not unseen[repeat].any() and not unseen[reverse].any()
    return x, y, {"repeat": repeat, "reverse": reverse}, unseen


def disclosed(x, cases, unseen):
    g = identity(x)
    n = len(cases["repeat"])
    return {"scored_train_rows": n, "unordered_fit_groups": len(np.unique(g[cases["repeat"]])),
            "heldout_rows": int(unseen.sum()), "unique_ordered_rows": {k: len(np.unique(v)) for k, v in cases.items()},
            "fit_iid_sha256": {k: digest_i64(v) for k, v in cases.items()},
            "unordered_fit_sequence_sha256": digest_i64(g[cases["repeat"]]),
            "heldout_sha256": digest_i64(np.flatnonzero(unseen))}


def digest_i64(arr):
    from hashlib import sha256

    return sha256(arr.astype("<i8", copy=False).tobytes()).hexdigest()


def freeze(work):
    locks = {}
    for s, level in product(SEEDS, ("low", "high")):
        x, _, cases, unseen = construction(s, level)
        locks[f"{s}-{level}"] = disclosed(x, cases, unseen)
    assert all(locks[f"{s}-low"]["heldout_sha256"] == locks[f"{s}-high"]["heldout_sha256"] for s in SEEDS)
    write(work / "ld-modular-coverage-manifest.json", {"protocol": PROTOCOL,
          "source_sha256": digest(Path(__file__)), "reference_runner_sha256": digest(Path(__file__).with_name(
              "kam_modular_addition_dynamics.py")), "fixtures": fixture(), "seeds": SEEDS, "conditions": CONDITIONS,
          "panels": locks, "max_epochs": AGES[-1], "min_difference_pp": 20,
          "primary_orientation": "reverse", "threshold_coverage_high_pct": .95,
          "ordinary_accuracy_uses_only_unseen_unordered": True})


@torch.no_grad()
def score(model, train, test):
    values = []
    for ids, gold in (train, test):
        logits = torch.cat([model(m) for m in ids.split(2048)])
        ce = float(F.cross_entropy(logits, gold))
        accuracy = float((logits.argmax(dim=1) == gold).float().mean())
        values.append((ce, accuracy))
    return {"train_nll": values[0][0], "train_accuracy": values[0][1], "heldout_nll": values[1][0],
            "heldout_accuracy": values[1][1]}


def run(work, seed, level, orientation, arm):
    from kam_modular_addition_graph_retry import GraphSafeDecoder, check

    f = work / "ld-modular-coverage-manifest.json"
    lock = read(f)
    assert lock["protocol"] == PROTOCOL and lock["source_sha256"] == digest(Path(__file__))
    assert lock["reference_runner_sha256"] == digest(Path(__file__).with_name("kam_modular_addition_dynamics.py"))
    assert torch.cuda.get_device_name() == L4
    assurance = check(seed) if arm == "K1" else None
    x, y, views, test = construction(seed, level)
    assert disclosed(x, views, test) == lock["panels"][f"{seed}-{level}"]
    ids = views[orientation]
    dev = torch.device("cuda")
    antecedent = (torch.as_tensor(x[ids], device=dev), torch.as_tensor(y[ids], device=dev))
    conditional = (torch.as_tensor(x[test], device=dev), torch.as_tensor(y[test], device=dev))
    model = GraphSafeDecoder(seed, arm).to(dev)
    assert sum(p.numel() for p in model.parameters()) == lock["fixtures"][arm]
    observations = {"0": score(model, antecedent, conditional)}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    perform, done, state = graph_step(model, *antecedent, True)
    for age in AGES[1:]:
        for _ in range(done, age):
            perform()
        done = age
        torch.cuda.synchronize()
        assert {int(p["step"]) for p in state.state.values()} == {age}
        values = score(model, antecedent, conditional)
        assert all(np.isfinite(v) for v in values.values())
        observations[str(age)] = values
        if age % 4000 == 0:
            print(seed, level, orientation, arm, age, values["heldout_accuracy"], flush=True)
    write(work / f"modular-coverage-{seed}-{level}-{orientation}-{arm}.json", {
        "protocol": PROTOCOL, "manifest_sha256": digest(f), "source_sha256": lock["source_sha256"], "seed": seed,
        "arm": arm, "coverage": level, "orientation": orientation, "scores": observations, "shape_only_topk_audit": assurance,
        "runtime_seconds": perf_counter() - started, "peak_gpu_bytes": torch.cuda.max_memory_allocated(), "gpu": L4,
    })


def summary(work, output):
    f = work / "ld-modular-coverage-manifest.json"
    lock = read(f)
    assert lock["protocol"] == PROTOCOL and lock["source_sha256"] == digest(Path(__file__))
    signatures = {f.stem: digest(f)}
    data = {}
    for seed, (level, orientation, arm) in product(SEEDS, CONDITIONS):
        key = f"{level}-{orientation}-{arm}"
        p = work / f"modular-coverage-{seed}-{key}.json"
        r = read(p)
        assert (r["seed"], r["coverage"], r["orientation"], r["arm"]) == (seed, level, orientation, arm)
        assert r["manifest_sha256"] == digest(f) and r["source_sha256"] == lock["source_sha256"]
        if arm == "K1":
            assert r["shape_only_topk_audit"]["exact_forward_and_gradients_at_open_gate"]
        signatures[p.stem] = digest(p)
        a = r["scores"]
        stable = next((i for i, j in zip(AGES, AGES[1:]) if min(a[str(i)]["heldout_accuracy"],
                     a[str(j)]["heldout_accuracy"]) >= .95), None)
        data.setdefault(str(seed), {})[key] = {
            "stable95_updates": stable, "final_accuracy": a[str(AGES[-1])]["heldout_accuracy"],
            "final_nll": a[str(AGES[-1])]["heldout_nll"], "runtime_seconds": r["runtime_seconds"], "trace": a}
    deltas = {}
    for seed, a in data.items():
        def accuracy(name):
            return a[name]["final_accuracy"]
        deltas[seed] = {"coverage_fixed_reverse": accuracy("high-reverse-T0") - accuracy("low-reverse-T0"),
                        "coverage_fixed_repeat": accuracy("high-repeat-T0") - accuracy("low-repeat-T0"),
                        "within_high_orientation": accuracy("high-reverse-T0") - accuracy("high-repeat-T0"),
                        "within_low_orientation": accuracy("low-reverse-T0") - accuracy("low-repeat-T0"),
                        "K1_minus_T1": accuracy("high-reverse-K1") - accuracy("high-reverse-T1")}
    coverage_gate = sum(a["coverage_fixed_reverse"] >= .2 and data[seed]["high-reverse-T0"]["stable95_updates"] is not None
                        for seed, a in deltas.items()) >= 2
    write(output, {"protocol": PROTOCOL, "raw_sha256": signatures, "coverage_gate": coverage_gate,
                   "data": data, "paired_seed_deltas": deltas})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", "run", "summary"))
    p.add_argument("work", type=Path)
    p.add_argument("--index", type=int, choices=range(len(SEEDS) * len(CONDITIONS)))
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    torch.set_float32_matmul_precision("highest")
    if a.phase == "freeze":
        torch.set_num_threads(1)
        freeze(a.work)
    elif a.phase == "run":
        seed, (level, orientation, arm) = list(product(SEEDS, CONDITIONS))[a.index]
        run(a.work, seed, level, orientation, arm)
    else:
        summary(a.work, a.output)
