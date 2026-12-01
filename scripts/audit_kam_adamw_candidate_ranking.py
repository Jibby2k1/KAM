#!/usr/bin/env python3
"""Audit whether development gradient dots predict one-step heldout gain."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import cross_entropy

from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import (
    OPTIONS, PROTOCOL as FIT_PROTOCOL, ROOT, SEEDS, SOURCE, STEP_BATCH, TASKS, WIDTH,
    bundle_hash, file_hash, generate, model,
)
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld09-11-adamw-candidate-ranking-v1"
ARMS = ("K1", "T1")
STATES = ("historical", "fresh")
AGES = (1024, 4096)
WIDTHS = (48, 80)
PROBE_WIDTH = 80
WINDOWS, DEV_PER_TASK, TEST_PER_TASK = 8, 12, 96
DATA = {"candidate": (1013471, 5911), "development": (1013479, 5923), "test": (1013501, 5939)}
SOURCES = (*SOURCE, "scripts/audit_kam_adamw_candidate_ranking.py")


def data():
    specs = {
        "candidate": ((WIDTH,), WINDOWS*STEP_BATCH),
        "development": ((PROBE_WIDTH,), WINDOWS*DEV_PER_TASK),
        "test": (WIDTHS, TEST_PER_TASK),
    }
    panels, pins = {}, {}
    for name, (widths, count) in specs.items():
        seed, split = DATA[name]
        panels[name], pins[name] = {}, {}
        for w in widths:
            rows = generate(seed, split, count, w)
            panels[name][w] = [(torch.as_tensor(x.astype(np.int64)), torch.as_tensor(y.astype(np.int64)))
                               for x, y in rows]
            pins[name][str(w)] = {t: bundle_hash(*r) for t, r in zip(TASKS, rows, strict=True)}
    hashes = [h for widths in pins.values() for tasks in widths.values() for h in tasks.values()]
    assert len(hashes) == len(set(hashes))
    return panels, pins


def file_attestation(checkpoints, arm, seed):
    key = f"{arm}-{seed}"
    outcome = checkpoints/f"ld-acquisition-{key}.json"
    assert file_hash(outcome) == file_hash(checkpoints/key/"outcome.json")
    row = read(outcome)
    assert (row["arm"], row["seed"], row["protocol"]) == (arm, seed, FIT_PROTOCOL)
    return row, file_hash(outcome)


def freeze(work, checkpoints):
    work.mkdir(parents=True, exist_ok=True)
    checkpoint_manifest = checkpoints/"manifest.json"
    base = read(checkpoint_manifest)
    assert base["protocol"] == FIT_PROTOCOL and base["seeds"] == list(SEEDS)
    assert all(file_hash(ROOT/p) == h for p, h in base["sources"].items())
    source_hash = file_hash(checkpoint_manifest)
    sources = {}
    _, pins = data()
    compared_hashes = {h for widths in pins.values() for tasks in widths.values() for h in tasks.values()}
    assert not any(h in compared_hashes for panels in base["heldout_hashes"].values()
                   for tasks in panels.values() for h in tasks.values())
    for arm in ARMS:
        for seed in SEEDS:
            row, receipt = file_attestation(checkpoints, arm, seed)
            assert row["manifest_sha256"] == source_hash
            assert not compared_hashes.intersection(row["train_sample_sha256"].values())
            key = f"{arm}-{seed}"
            ages = {str(a): file_hash(checkpoints/key/f"{a}.pt") for a in AGES}
            assert all(row["trace"][a]["checkpoint_sha256"] == h for a, h in ages.items())
            sources[key] = {"fit_receipt_sha256": receipt, "checkpoint_sha256": ages,
                            "parameters": row["params"]}
    write_json(work/"manifest.json", {
        "protocol": PROTOCOL, "sources": {n: file_hash(ROOT/n) for n in SOURCES},
        "arms": ARMS, "states": STATES, "ages": AGES, "seeds": SEEDS, "tasks": TASKS,
        "checkpoint_manifest_sha256": source_hash, "checkpoints": sources,
        "candidate_width": WIDTH, "probe_width": PROBE_WIDTH, "test_widths": WIDTHS,
        "windows": WINDOWS, "candidate_batch": STEP_BATCH, "dev_per_skill_per_window": DEV_PER_TASK,
        "test_per_skill_per_width": TEST_PER_TASK, "panel_sha256": pins, "panel_streams": DATA,
        "objective": "original unnormalized eight-class NLL; equal target-skill macro",
        "optimizer": "restore pinned AdamW hyperparameters and weight/moment tensors, CPU single-tensor path",
        "baseline": "same weights/state with explicit zero gradients; untouched weight scores retained",
        "primary": "step 4096, width 80, historical AdamW incremental test gain from selecting the update-aware "
                   "candidate rather than the raw gradient-dot candidate",
        "bootstrap": "paired seed, probe-window and test-episode resampling; same draws in both architectures",
        "scope": "one-step diagnostic on already trained sinusoidal checkpoints",
    })


def vector(chunks):
    return torch.cat([p.detach().reshape(-1).double() for p in chunks])


def grads(net, inputs, start, count):
    sums = [cross_entropy(net(x[start:start+count])[:, -1, :OPTIONS], y[start:start+count]) for x, y in inputs]
    return tuple(g.detach().clone() for g in torch.autograd.grad(torch.stack(sums).mean(), tuple(net.parameters())))


@torch.inference_mode()
def test_losses(net, heldout):
    result = {}
    for w, tasks in heldout.items():
        result[str(w)] = torch.stack([
            torch.cat([cross_entropy(net(xb)[:, -1, :OPTIONS].double(), yb, reduction="none")
                       for xb, yb in zip(x.split(48), y.split(48), strict=True)])
            for x, y in tasks
        ])
    return result


def step(net, state, base, gradient, restore_moments, age):
    net.load_state_dict(base)
    spec = deepcopy(state)
    for group in spec["param_groups"]:
        group.update(fused=False, foreach=False, capturable=False)
    if not restore_moments:
        spec["state"] = {}
    optimizer = torch.optim.AdamW(net.parameters(), fused=False, foreach=False)
    optimizer.load_state_dict(spec)
    assert len(base) == len(tuple(net.state_dict()))
    for p, g in zip(net.parameters(), gradient, strict=True):
        p.grad = g.clone()
    optimizer.step()
    assert {int(v["step"]) for v in optimizer.state.values()} == {age+1 if restore_moments else 1}
    return vector(net.parameters())


def run(work, checkpoints, arm, seed):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mha.set_fastpath_enabled(False)
    manifest_path = work/"manifest.json"
    manifest = read(manifest_path)
    assert manifest["protocol"] == PROTOCOL
    assert all(file_hash(ROOT/p) == h for p, h in manifest["sources"].items())
    assert file_hash(checkpoints/"manifest.json") == manifest["checkpoint_manifest_sha256"]
    key = f"{arm}-{seed}"
    row, outcome_hash = file_attestation(checkpoints, arm, seed)
    assert row["manifest_sha256"] == manifest["checkpoint_manifest_sha256"]
    receipt = manifest["checkpoints"][key]
    assert receipt["fit_receipt_sha256"] == outcome_hash
    panels, pins = data()
    assert pins == manifest["panel_sha256"]
    results = {}
    with sdpa_kernel(SDPBackend.MATH):
        for age in AGES:
            path = checkpoints/key/f"{age}.pt"
            assert file_hash(path) == receipt["checkpoint_sha256"][str(age)]
            restored = torch.load(path, map_location="cpu", weights_only=True)
            assert restored["step"] == age and restored["manifest_sha256"] == row["manifest_sha256"]
            assert restored["train_hashes"] == row["train_sample_sha256"]
            state, base = restored["optimizer"], restored["model"]
            net = model(seed, arm, "cpu").eval()
            clone = model(seed, arm, "cpu").eval()
            net.load_state_dict(base)
            assert sum(p.numel() for p in net.parameters()) == receipt["parameters"]
            assert {int(v["step"]) for v in state["state"].values()} == {age}
            frozen = vector(net.parameters())
            initial = test_losses(net, panels["test"])
            zeros = tuple(torch.zeros_like(p) for p in net.parameters())
            zero_update, zero_loss = {}, {}
            for flavor in STATES:
                zero_update[flavor] = step(clone, state, base, zeros, flavor == "historical", age)
                zero_loss[flavor] = test_losses(clone, panels["test"])
            groups = []
            for window in range(WINDOWS):
                development = vector(grads(net, panels["development"][PROBE_WIDTH],
                                           window*DEV_PER_TASK, DEV_PER_TASK))
                candidates = {}
                for task, samples in zip(TASKS, panels["candidate"][WIDTH], strict=True):
                    candidate_gradients = grads(net, [samples], window*STEP_BATCH, STEP_BATCH)
                    item = {"raw_dot": float(development @ vector(candidate_gradients))}
                    for flavor in STATES:
                        updated = step(clone, state, base, candidate_gradients, flavor == "historical", age)
                        delta = updated - zero_update[flavor]
                        evaluated = test_losses(clone, panels["test"])
                        item[flavor] = {
                            "linear_incremental_gain": float(-(development @ delta)),
                            "incremental_update_l2": float(delta.norm()),
                            "test_incremental_gain": {w: (zero_loss[flavor][w]-evaluated[w]).tolist()
                                                     for w in zero_loss[flavor]},
                        }
                    candidates[task] = item
                groups.append({"candidates": candidates, "development_gradient_l2": float(development.norm())})
            assert torch.equal(vector(net.parameters()), frozen)
            assert {int(v["step"]) for v in state["state"].values()} == {age}
            results[str(age)] = {
                "windows": groups,
                "untouched_test_nll": {w: value.tolist() for w, value in initial.items()},
                "zero_gradient_update_l2": {flavor: float((frozen-value).norm())
                                            for flavor, value in zero_update.items()},
                "untouched_minus_zero_gradient_test_nll": {
                    flavor: {w: (initial[w]-scores[w]).tolist() for w in scores}
                    for flavor, scores in zero_loss.items()
                },
            }
    write_json(work/f"ld-adamw-rank-{key}.json", {
        "protocol": PROTOCOL, "manifest_sha256": file_hash(manifest_path),
        "fit_receipt_sha256": outcome_hash, "arm": arm, "seed": seed,
        "torch": str(torch.__version__), "results": results,
    })


def spearman(a, b):
    def ranks(x):
        tied = x[..., :, None] == x[..., None, :]
        rank = (x[..., :, None] > x[..., None, :]).sum(axis=-1) + .5*tied.sum(axis=-1)
        return rank-rank.mean(axis=-1, keepdims=True)

    p, q = ranks(a), ranks(b)
    den = (np.linalg.norm(p, axis=-1)*np.linalg.norm(q, axis=-1))
    corr = (p*q).sum(axis=-1)
    assert (den > 0).all()
    return corr / den


def interval(raw):
    # These axes are paired seed, arm, probe window, test skill, test episode.
    assert raw.shape == (len(SEEDS), len(ARMS), WINDOWS, len(TASKS), TEST_PER_TASK)
    values = raw.mean(axis=1)
    rng = np.random.default_rng(1013517)
    fixed, crossed = [], []
    for _ in range(100):
        ep = rng.integers(TEST_PER_TASK, size=(50, len(TASKS), TEST_PER_TASK))
        resampled = values[:, :, np.arange(len(TASKS))[None, :, None], ep].mean(axis=(3,4))
        assert resampled.shape == (len(SEEDS), WINDOWS, 50)
        fixed.extend(resampled.mean(axis=(0, 1)))
        for i in range(50):
            ss = rng.integers(len(SEEDS), size=len(SEEDS))
            ww = rng.integers(WINDOWS, size=WINDOWS)
            crossed.append(resampled[ss[:, None], ww[None, :], i].mean())
    return {"delta": float(values.mean()), "by_seed": values.mean(axis=(1,2,3)).tolist(),
            "episode_only_interval": np.quantile(fixed, [.025, .975]).tolist(),
            "seed_window_episode_interval": np.quantile(crossed, [.025, .975]).tolist()}


def summarize(work, output):
    manifest_path = work/"manifest.json"
    frozen = read(manifest_path)
    raw, checksums = {}, {}
    for seed in SEEDS:
        for arm in ARMS:
            name = f"ld-adamw-rank-{arm}-{seed}"
            path = work/f"{name}.json"
            row = read(path)
            assert (row["seed"], row["arm"], row["protocol"]) == (seed, arm, PROTOCOL)
            assert row["manifest_sha256"] == file_hash(manifest_path)
            assert row["fit_receipt_sha256"] == frozen["checkpoints"][f"{arm}-{seed}"]["fit_receipt_sha256"]
            checksums[name] = file_hash(path)
            raw[seed, arm] = row["results"]
    tables, primary = {}, None
    for age in map(str, AGES):
        current = [[raw[s,a][age] for a in ARMS] for s in SEEDS]
        candidate = [[[w["candidates"] for w in c["windows"]] for c in group] for group in current]
        raw_dots = np.asarray([[[[w[t]["raw_dot"] for t in TASKS] for w in c] for c in group]
                               for group in candidate])
        selection = np.argmax(raw_dots, axis=-1)
        targets = {}
        for flavor in STATES:
            updates = np.asarray([[[[w[t][flavor]["linear_incremental_gain"] for t in TASKS]
                                    for w in c] for c in group] for group in candidate])
            choice = np.argmax(updates, axis=-1)
            ranking = spearman(raw_dots, updates)
            widths = {}
            for w in map(str, WIDTHS):
                full = np.asarray([[[[z[t][flavor]["test_incremental_gain"][w] for t in TASKS]
                                    for z in c] for c in group] for group in candidate])
                assert full.shape == (len(SEEDS),len(ARMS),WINDOWS,len(TASKS),len(TASKS),TEST_PER_TASK)
                observed = full.mean(axis=(-2,-1))
                assert np.isfinite(full).all()
                ix = np.indices(selection.shape)
                aligned = full[ix[0],ix[1],ix[2],choice] - full[ix[0],ix[1],ix[2],selection]
                selected_outcomes = {
                    "raw": full[ix[0],ix[1],ix[2],selection],
                    "update_aware": full[ix[0],ix[1],ix[2],choice],
                    "uniform": full.mean(axis=3),
                }
                if age == "4096" and flavor == "historical" and w == "80":
                    primary = interval(aligned)
                base = np.asarray([[c["untouched_minus_zero_gradient_test_nll"][flavor][w]
                                    for c in group] for group in current])
                result = {}
                for j, arm in enumerate(ARMS):
                    result[arm] = {
                        "mean_spearman_raw_vs_test": float(spearman(raw_dots[:,j], observed[:,j]).mean()),
                        "mean_spearman_update_aware_vs_test": float(spearman(updates[:,j], observed[:,j]).mean()),
                        "top_choice_agreement_raw_vs_test": float((selection[:,j] == observed[:,j].argmax(-1)).mean()),
                        "top_choice_agreement_update_aware_vs_test": float((choice[:,j] == observed[:,j].argmax(-1)).mean()),
                        "incremental_test_gain": {k: float(v[:,j].mean()) for k,v in selected_outcomes.items()},
                        "untouched_minus_zero_gradient_test_nll": float(base[:,j].mean()),
                        "from_untouched_test_gain": {k: float(v[:,j].mean()+base[:,j].mean())
                                                     for k,v in selected_outcomes.items()},
                        "uniform_candidate_incremental_test_gain_by_seed": (
                            selected_outcomes["uniform"][:,j].mean(axis=(1,2,3)).tolist()),
                    }
                widths[w] = result
            targets[flavor] = {"test": widths, "development_score_rank_agreement": {
                a: {"mean_spearman": float(ranking[:, j].mean()),
                    "top_choice_agreement": float((selection[:,j] == choice[:,j]).mean()),
                    "spearman_by_seed": ranking[:,j].mean(axis=1).tolist()}
                for j, a in enumerate(ARMS)
            }}
        tables[age] = targets
    assert primary is not None
    write_json(output, {
        "protocol": PROTOCOL+"-summary", "manifest_sha256": file_hash(manifest_path),
        "raw_sha256": checksums, "primary": primary, "diagnostics": tables,
        "uncertainty": "episode-only and crossed paired seed, window and task-stratified test episode; "
                       "the width, architecture and horizon comparisons outside the primary are descriptive",
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze","run","summary"))
    p.add_argument("work", type=Path)
    p.add_argument("other", type=Path, help="checkpoint directory or summary path")
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--seed", type=int, choices=SEEDS)
    a = p.parse_args()
    if a.phase == "freeze":
        freeze(a.work, a.other)
    elif a.phase == "run":
        run(a.work, a.other, a.arm, a.seed)
    else:
        summarize(a.work, a.other)
