#!/usr/bin/env python3
"""Extend locked pair-coverage training and score matched mechanistic interventions."""

import argparse
import gzip
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import kam
import kam_modular_addition_coverage as original
import kam_modular_addition_dynamics as reference
import kam_modular_addition_graph_retry as captured

PROTOCOL = "kam-ld03-modular-fixed-coverage-exposure-v1"
ARMS = ("T0", "T1", "K0", "K1")
LEVELS = ("low", "high")
DESIGN = tuple(product(original.SEEDS, ARMS, LEVELS))
ORIENTATION = "reverse"
AGES = (*reference.AGES, *range(44000, 120001, 4000))
OLD_ENDPOINT = reference.AGES[-1]
MECHANISM_AGES = (OLD_ENDPOINT, AGES[-1])
MEMORY_SHIFTS = (1, 17, 31)


def source_hashes():
    files = [Path(module.__file__) for module in (original, reference, captured)]
    files.append(Path(__file__))
    root = Path(kam.__file__).parent
    hashes = {p.name: reference.digest(p) for p in files}
    hashes.update({f"kam/{p.relative_to(root).as_posix()}": reference.digest(p) for p in root.rglob("*.py")})
    return hashes


def classifier(seed, arm, device):
    model = captured.GraphSafeDecoder(seed, "K1" if arm == "K0" else arm)
    if arm == "K0":
        model.bank.config.geometry_mode = "fixed_random"
        model.bank.keys.requires_grad_(False)
        model.arm = "K0"
    return model.to(device)


def verify_fixture():
    fixture = reference.fixture()
    seed = original.SEEDS[0]
    fixed, learned = [classifier(seed, arm, "cpu") for arm in ("K0", "K1")]
    for key, state in learned.state_dict().items():
        torch.testing.assert_close(fixed.state_dict()[key], state, rtol=0, atol=0)
    assert not fixed.bank.keys.requires_grad and learned.bank.keys.requires_grad
    assert all(p.requires_grad for n, p in fixed.named_parameters() if n != "bank.keys")
    fixture["K0"] = sum(p.numel() for p in fixed.parameters())
    assert fixture["K0"] == fixture["K1"]
    return fixture


def case_name(seed, arm, level):
    return f"{seed}-{level}-{arm}"


def freeze(work, previous):
    with gzip.open(previous, "rt") as file:
        archive = json.load(file)
    old = json.loads(archive["ld-modular-coverage-manifest"])
    hashes = source_hashes()
    assert old["protocol"] == original.PROTOCOL
    assert hashes[Path(original.__file__).name] == old["source_sha256"]
    assert hashes[Path(reference.__file__).name] == old["reference_runner_sha256"]
    fixtures = verify_fixture()
    assert all(fixtures[k] == v for k, v in old["fixtures"].items())

    panels = {}
    anchors = {}
    for seed, arm, level in DESIGN:
        x, _, views, heldout = original.construction(seed, level)
        disclosure = original.disclosed(x, views, heldout)
        assert disclosure == old["panels"][f"{seed}-{level}"]
        panels[f"{seed}-{level}"] = disclosure
        previous_name = f"modular-coverage-{seed}-{level}-{ORIENTATION}-{arm}"
        if previous_name in archive:
            record = json.loads(archive[previous_name])
            assert all(record["scores"][str(age)] is not None for age in (0, OLD_ENDPOINT))
            anchors[case_name(seed, arm, level)] = {
                "source_record": previous_name,
                "accuracy_at_40000": record["scores"][str(OLD_ENDPOINT)]["heldout_accuracy"],
            }
    assert len(anchors) == 4 * len(original.SEEDS)
    work.mkdir(parents=True, exist_ok=True)
    reference.write(work / "ld-modular-exposure-manifest.json", {
        "protocol": PROTOCOL,
        "source_sha256": hashes,
        "source_archive_sha256": reference.digest(previous),
        "panels": panels,
        "fixtures": fixtures,
        "cases": DESIGN,
        "prime": reference.PRIME,
        "orientation": ORIENTATION,
        "ages": AGES,
        "mechanism_ages": MECHANISM_AGES,
        "optimizer": {"type": "full-batch fused AdamW with CUDA graph", "learning_rate": .001,
                      "betas": [.9, .98], "weight_decay": 1.},
        "old_accuracy_anchors": anchors,
        "max_anchor_accuracy_error": .02,
        "gate": {
            "minimum_delayed_low_seeds_per_arm": 2,
            "low_delayed_required_fit_accuracy": .99,
            "low_delayed_max_holdout_at_first_fit": .15,
            "low_delayed_max_holdout_at_40000_exclusive": .95,
            "low_delayed_stability_threshold": .95,
            "low_delayed_stability_requirement": "two adjacent post-40000 observations and final accuracy at threshold",
            "minimum_seeds_low_k1_advantage": 3,
            "min_low_k1_advantage_over_t1": .10,
            "minimum_seeds_high_coverage_advantage": 2,
            "min_high_t0_advantage_over_low_t0": .20,
        },
    })


@torch.no_grad()
def weight_and_embedding(model):
    buffer = {name: float(param.detach().norm()) for name, param in model.named_parameters()}
    spectrum = torch.fft.rfft(model.tokens.weight[:-1].double(), dim=0).abs().square().sum(dim=1)
    return {"weight_l2": buffer, "embedding_fourier_power": spectrum.tolist()}


@torch.no_grad()
def additive_power(model, full):
    """Measure f(a+b) spectral energy relative to the whole nonconstant tensor energy."""
    components = {"attention_inputs": [], "ff_output": [], "logits": []}

    def heads(_module, operands):
        head_input = operands[0].reshape(len(operands[0]), reference.HEADS, -1)
        components["attention_inputs"].append(head_input.detach())

    def trace(name):
        def append(_module, _operands, output):
            components[name].append(output.detach())
        return append

    handles = [model.attn_out.register_forward_pre_hook(heads),
               model.ff_out.register_forward_hook(trace("ff_output"))]
    if model.bank is not None:
        components["bank_output"] = []
        handles.append(model.bank.register_forward_hook(trace("bank_output")))
    try:
        for tokens in full.split(2048):
            components["logits"].append(model(tokens))
    finally:
        for handle in handles:
            handle.remove()
    numbers = {}
    prime = reference.PRIME
    indices = torch.arange(1, prime, device=full.device)
    for name, parts in components.items():
        tensor = torch.cat(parts).reshape(prime, prime, -1).float()
        if name == "attention_inputs":
            tensor = tensor.reshape(prime, prime, reference.HEADS, -1)
        power = torch.fft.fft2(tensor, dim=(0, 1)).abs().square()
        power[0, 0] = 0
        nonconstant = power.sum(dim=(0, 1, power.ndim - 1))
        additive = power[indices, indices].sum(dim=(0, power.ndim - 2))
        numbers[name] = {
            "nonconstant_power": nonconstant.tolist(),
            "nonconstant_power_share_on_k_equals_l": torch.where(
                nonconstant > 0, additive / nonconstant, 0).tolist(),
        }
    return numbers


@torch.no_grad()
def interventions(model, train, test):
    result = reference.mechanism(model, *test, torch.zeros(len(test[0]), dtype=torch.bool, device=test[0].device))
    per_head = {}
    for head in range(reference.HEADS):
        def remove(_module, args):
            original, = args
            clone = original.clone()
            clone.unflatten(-1, (reference.HEADS, -1))[..., head, :] = 0
            return (clone,)

        handle = model.attn_out.register_forward_pre_hook(remove)
        try:
            per_head[str(head)] = original.score(model, train, test)
        finally:
            handle.remove()
    result["individual_attention_head_removal"] = per_head
    if model.bank is not None:
        values = model.bank.experts.values
        intact = values.detach().clone()
        reordered = {}
        try:
            for shift in MEMORY_SHIFTS:
                values.copy_(intact.roll(shift, dims=0))
                reordered[str(shift)] = original.score(model, train, test)
        finally:
            values.copy_(intact)
        result["key_value_shuffle_cyclic_shift"] = reordered
    return result


def run(work, index):
    path = work / "ld-modular-exposure-manifest.json"
    lock = reference.read(path)
    assert lock["protocol"] == PROTOCOL and lock["source_sha256"] == source_hashes()
    assert lock["orientation"] == ORIENTATION and tuple(lock["ages"]) == AGES
    seed, arm, level = DESIGN[index]
    assert lock["cases"][index] == [seed, arm, level]
    assert torch.cuda.get_device_name() == original.L4
    router_audit = captured.check(seed) if arm.startswith("K") else None
    x, y, views, heldout = original.construction(seed, level)
    assert original.disclosed(x, views, heldout) == lock["panels"][f"{seed}-{level}"]
    device = torch.device("cuda")
    fit = views[ORIENTATION]
    train = (torch.as_tensor(x[fit], device=device), torch.as_tensor(y[fit], device=device))
    test = (torch.as_tensor(x[heldout], device=device), torch.as_tensor(y[heldout], device=device))
    full = torch.as_tensor(x, device=device)

    model = classifier(seed, arm, device)
    params = sum(p.numel() for p in model.parameters())
    assert params == lock["fixtures"][arm]
    frozen = model.bank.keys.detach().clone() if arm == "K0" else None
    notes = {}
    scores = {"0": original.score(model, train, test) | weight_and_embedding(model)}
    snapshot_dir = work / "snapshots" / case_name(seed, arm, level)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    perform, done, state = reference.graph_step(model, *train, True)
    training_peak_gpu_bytes = torch.cuda.max_memory_allocated()
    for age in AGES[1:]:
        for _ in range(done, age):
            perform()
        torch.cuda.synchronize()
        done = age
        assert {int(p["step"]) for p in state.state.values()} == {age}
        scores[str(age)] = original.score(model, train, test) | weight_and_embedding(model)
        if age % 4000 == 0:
            print(seed, arm, level, age, scores[str(age)]["heldout_accuracy"], flush=True)
        if age in MECHANISM_AGES:
            file = snapshot_dir / f"{age}.pt"
            staged = file.with_suffix(".pending")
            torch.save({"age": age, "state": model.state_dict()}, staged)
            staged.replace(file)
            notes[str(age)] = {
                "snapshot_sha256": reference.digest(file),
                "fourier_additive_power": additive_power(model, full),
                "interventions": interventions(model, train, test),
            }
    if frozen is not None:
        torch.testing.assert_close(model.bank.keys, frozen, rtol=0, atol=0)
    total_seconds = perf_counter() - started
    historical = lock["old_accuracy_anchors"].get(case_name(seed, arm, level))
    anchor_delta = scores[str(OLD_ENDPOINT)]["heldout_accuracy"] - historical["accuracy_at_40000"] if historical else None
    reference.write(work / f"modular-exposure-{case_name(seed, arm, level)}.json", {
        "protocol": PROTOCOL, "manifest_sha256": reference.digest(path), "seed": seed,
        "arm": arm, "coverage": level, "orientation": ORIENTATION, "scores": scores, "mechanism": notes,
        "historical_accuracy_anchor_delta": anchor_delta, "shape_only_topk_audit": router_audit,
        "params": params, "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "frozen_keys_preserved": True if frozen is not None else None,
        "runtime_seconds": total_seconds, "training_peak_gpu_bytes": training_peak_gpu_bytes,
        "combined_peak_gpu_bytes": torch.cuda.max_memory_allocated(),
        "gpu": original.L4, "torch": str(torch.__version__),
    })


def summary(work, output):
    path = work / "ld-modular-exposure-manifest.json"
    lock = reference.read(path)
    assert lock["protocol"] == PROTOCOL and lock["source_sha256"] == source_hashes()
    sig = reference.digest(path)
    hashes = {path.stem: sig}
    data = {}
    gates = lock["gate"]
    for seed, arm, level in DESIGN:
        key = case_name(seed, arm, level)
        p = work / f"modular-exposure-{key}.json"
        record = reference.read(p)
        assert (record["manifest_sha256"], record["seed"], record["arm"], record["coverage"]) == (sig, seed, arm, level)
        assert record["protocol"] == PROTOCOL and record["orientation"] == ORIENTATION
        assert record["frozen_keys_preserved"] is (True if arm == "K0" else None)
        if arm.startswith("K"):
            assert record["shape_only_topk_audit"]["exact_forward_and_gradients_at_open_gate"]
        hashes[p.stem] = reference.digest(p)
        trace = record["scores"]
        assert set(trace) == {str(age) for age in AGES}
        assert set(record["mechanism"]) == {str(age) for age in MECHANISM_AGES}
        fit_age = next((age for age in AGES if trace[str(age)]["train_accuracy"] >=
                        gates["low_delayed_required_fit_accuracy"]), None)

        def heldout(age):
            return trace[str(age)]["heldout_accuracy"]

        threshold = gates["low_delayed_stability_threshold"]
        stable = next((age for age, later in zip(AGES, AGES[1:]) if min(heldout(age), heldout(later)) >= threshold), None)
        anchor_delta = record["historical_accuracy_anchor_delta"]
        data.setdefault(str(seed), {})[f"{level}-{arm}"] = {
            "first_99_train_updates": fit_age, "stable_95_heldout_updates": stable,
            "heldout_accuracy_at_40000": heldout(OLD_ENDPOINT), "heldout_accuracy_at_120000": heldout(AGES[-1]),
            "heldout_nll_final": trace[str(AGES[-1])]["heldout_nll"],
            "delayed_beyond_40000": (fit_age is not None and fit_age <= OLD_ENDPOINT and
                                     heldout(fit_age) <= gates["low_delayed_max_holdout_at_first_fit"] and
                                     heldout(OLD_ENDPOINT) < gates["low_delayed_max_holdout_at_40000_exclusive"] and
                                     stable is not None and stable > OLD_ENDPOINT and heldout(AGES[-1]) >= threshold),
            "historical_accuracy_anchor_delta": anchor_delta,
            "anchor_within_tolerance": abs(anchor_delta) <= lock["max_anchor_accuracy_error"] if anchor_delta is not None else None,
            "trace": trace, "mechanism": record["mechanism"],
            "runtime": {key: record[key] for key in ("runtime_seconds", "training_peak_gpu_bytes", "combined_peak_gpu_bytes",
                                                     "params", "trainable_params", "gpu", "torch")},
        }
    paired = {}
    for seed, row in data.items():
        def final(cell):
            return row[cell]["heldout_accuracy_at_120000"]
        paired[seed] = {
            "T0_high_minus_low": final("high-T0") - final("low-T0"),
            "K1_low_minus_T1_low": final("low-K1") - final("low-T1"),
            "K1_low_minus_K0_low": final("low-K1") - final("low-K0"),
        }

    stable = {arm: sum(row[f"low-{arm}"]["delayed_beyond_40000"] for row in data.values()) for arm in ARMS}
    reference.write(output, {
        "protocol": PROTOCOL, "raw_sha256": hashes, "data": data,
        "paired_seed_deltas": paired, "low_coverage_delayed_seeds": stable,
        "decisions": {
            "all_historical_anchors_reproduced": all(cell["anchor_within_tolerance"] is not False
                                                     for row in data.values() for cell in row.values()),
            "low_coverage_delayed_by_arm": {arm: count >= gates["minimum_delayed_low_seeds_per_arm"]
                                            for arm, count in stable.items()},
            "high_coverage_T0_advantage": sum(row["T0_high_minus_low"] >= gates["min_high_t0_advantage_over_low_t0"]
                                              for row in paired.values()) >= gates["minimum_seeds_high_coverage_advantage"],
            "K1_advantage_at_low_coverage": sum(row["K1_low_minus_T1_low"] >= gates["min_low_k1_advantage_over_t1"]
                                                for row in paired.values()) >= gates["minimum_seeds_low_k1_advantage"],
        },
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "run", "summary"))
    parser.add_argument("work", type=Path)
    parser.add_argument("--index", type=int, choices=range(len(DESIGN)))
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    if args.phase == "freeze":
        freeze(args.work, args.previous)
    elif args.phase == "run":
        run(args.work, args.index)
    else:
        summary(args.work, args.output)
