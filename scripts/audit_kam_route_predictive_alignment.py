#!/usr/bin/env python3
"""Compare conditional route and output Fisher in the same hidden coordinates."""

import argparse
from contextlib import ExitStack
from itertools import product
from pathlib import Path

import numpy as np
import torch

from audit_kam_markov_fisher import metrics, stable_softmax
from audit_kam_mixed_fisher import jacobians
from kam.memory.experts import VectorExperts
from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import D, OPTIONS, ROOT, SEEDS, SOURCE, TASKS, WIDTH, bundle_hash, file_hash, generate, model
from prepare_kam_qasper_sufficiency import read
from summarize_kam_mixed_rotary_replication import paired_intervals

PROTOCOL = "kam-ld08-route-predictive-alignment-v1"
ARMS = ("K0", "K1")
AGES = (0, 4096)
TASK_NAMES = ("delayed-copy", "association")
SPLITS = {"development": (1027109, 5843, 96), "test": (1027127, 5897, 192)}
RANK, RADIUS = 4, .25
RANDOM_BASES = 3
SOURCES = (*SOURCE, "scripts/audit_kam_route_predictive_alignment.py", "scripts/audit_kam_mixed_fisher.py",
           "scripts/audit_kam_markov_fisher.py", "scripts/summarize_kam_mixed_rotary_replication.py")
PRIMARY = {"age": 4096, "layer": 0, "task": "association", "arm": "K1", "min_incremental_route_kl": .00001,
           "min_favorable_seeds": 2}


def panels(split):
    seed, serial, count = SPLITS[split]
    raw = dict(zip(TASKS, generate(seed, serial, count, WIDTH), strict=True))
    return ({task:(torch.as_tensor(raw[task][0], dtype=torch.long), raw[task][1]) for task in TASK_NAMES},
            {task:bundle_hash(*raw[task]) for task in TASK_NAMES})


def route_fisher(keys, weights):
    """Conditional pullback inside a fixed selected-support region."""
    centered = keys - np.einsum("nk,nkd->nd", weights, keys)[:, None, :]
    return np.einsum("nk,nkd,nke->de", weights, centered, centered) / len(keys)


def metric_fixture():
    generator = torch.Generator().manual_seed(1027151)
    q = torch.randn(5, generator=generator, dtype=torch.double)
    keys = torch.randn(4, 5, generator=generator, dtype=torch.double)
    J = torch.func.jacrev(lambda z: (keys @ z).log_softmax(-1))(q)
    w = (keys @ q).softmax(-1)
    exact = (J.T @ (w[:, None] * J)).numpy()
    theory = route_fisher(keys[None].numpy(), w[None].numpy())
    np.testing.assert_allclose(theory, exact, atol=1e-14, rtol=1e-13)
    assert np.linalg.matrix_rank(theory, tol=1e-10) <= len(keys)-1
    difference = keys[:, None] - keys[None, :]
    pairwise = .5 * torch.einsum("k,l,kld,kle->de", w, w, difference, difference).numpy()
    np.testing.assert_allclose(theory, pairwise, atol=1e-14, rtol=1e-13)
    return {"autograd_max_abs_error":float(np.max(np.abs(theory-exact))),
            "pairwise_max_abs_error":float(np.max(np.abs(theory-pairwise)))}


def freeze(work, fits):
    work.mkdir(parents=True, exist_ok=True)
    parent = file_hash(fits / "manifest.json")
    checkpoints = {}
    for arm, seed in product(ARMS, SEEDS):
        key = f"{arm}-{seed}"
        src = fits / key
        receipt = read(src / "outcome.json")
        assert receipt["manifest_sha256"] == parent
        assert (receipt["arm"], receipt["seed"]) == (arm, seed)
        records = {str(a):receipt["trace"][str(a)]["checkpoint_sha256"] for a in AGES}
        assert all(file_hash(src / f"{a}.pt") == stamp for a, stamp in records.items())
        checkpoints[key] = {"fit_receipt_sha256":file_hash(src / "outcome.json"), "snapshots":records}
    write_json(work / "manifest.json", {
        "protocol":PROTOCOL, "parent_manifest_sha256":parent, "checkpoints":checkpoints,
        "sources":{name:file_hash(ROOT/name) for name in SOURCES},
        "arms":ARMS, "seeds":SEEDS, "ages":AGES, "width":WIDTH, "tasks":TASK_NAMES,
        "panel_sha256":{split:panels(split)[1] for split in SPLITS}, "rank":RANK,
        "l2_displacement":RADIUS, "random_bases":RANDOM_BASES, "primary":PRIMARY,
        "primary_contrast":"route-Fisher minus random for predictive KL under a router-only query edit",
        "metric_fixture":metric_fixture(),
        "probe_design":"directions formed on development. Average both signs at fixed norm on independent test episodes.",
        "precision":"CPU float64 checkpoint replay",
    })


def top_space(fisher):
    eig, directions = np.linalg.eigh(fisher)
    assert min(eig) >= -1e-10
    return {"eigenvalues":eig[::-1].tolist(), "trace":float(eig.sum())}, directions[:, -RANK:]


@torch.inference_mode()
def readout(net, layer, inputs, shift=None, *, route_only=False):
    lock = []
    logits = []
    router = net.memory_layers[layer].router

    def route_edit(_module, args):
        x, *others = args
        edited = x.reshape(-1, WIDTH, D).clone()
        edited[:, -1] += shift
        return (edited.reshape_as(x), *others)

    def hidden_edit(_module, _args, output):
        edited = output.clone()
        edited[:, -1] += shift
        return edited

    def capture(_module, args, result):
        ids = result.indices.reshape(-1, WIDTH, result.indices.shape[-1])[:, -1]
        weights = result.weights.reshape_as(result.indices).reshape(-1, WIDTH, ids.shape[-1])[:, -1]
        dense = torch.zeros(len(ids), args[1].shape[0], dtype=torch.double)
        dense.scatter_(1, ids, weights)
        lock.append((ids.sort(dim=-1).values, dense))

    with ExitStack() as stack:
        stack.callback(router.register_forward_hook(capture).remove)
        if shift is not None:
            handle = router.register_forward_pre_hook(route_edit) if route_only else net.blocks[layer].register_forward_hook(hidden_edit)
            stack.callback(handle.remove)
        for sample in inputs.split(64):
            logits.append(net(sample)[:, -1, :OPTIONS].log_softmax(-1))
    return torch.cat(logits).numpy(), torch.cat([r[0] for r in lock]).numpy(), torch.cat([r[1] for r in lock]).numpy()


def directions_response(net, layer, test, labels, base, spaces):
    native, old_support, old_weight = base
    sample_ids = np.arange(len(test))
    rows = {}
    directions = np.concatenate([bases.T for bases in spaces], axis=0)
    for name, route_only in (("route_only", True), ("full_hidden", False)):
        changed, tv, kl, nll = [], [], [], []
        for direction in directions:
            for sign in (-1,1):
                step = torch.as_tensor(sign * RADIUS * direction, dtype=torch.double)
                edited, supports, weight = readout(net, layer, test, step, route_only=route_only)
                changed.append(np.any(supports!=old_support, axis=-1))
                tv.append(.5 * np.abs(weight-old_weight).sum(axis=-1))
                kl.append((np.exp(native)*(native-edited)).sum(axis=-1))
                nll.append((native-edited)[sample_ids, labels])
        rows[name] = {key:np.mean(value, axis=0).tolist()
                      for key,value in (("route_set_changed",changed),("route_total_variation",tv),
                                        ("predictive_kl",kl),("gold_nll_delta",nll))}
    return rows


def case(net, layer, train, test, labels, rng):
    bank = net.memory_layers[layer]
    assert isinstance(bank.experts, VectorExperts) and bank.router.metric == "dot"
    assert bank.router.temperature > 0
    logits, hidden, j = jacobians(net, layer, train)
    output = metrics(j, stable_softmax(logits))["fisher"]
    with torch.inference_mode():
        selected = bank.route(torch.as_tensor(hidden, dtype=torch.double), return_diagnostics=False)
        key = bank.keys[selected.indices].numpy()/bank.router.temperature
        weight = selected.weights.numpy()
    routing = route_fisher(key, weight)
    eig_router, R = top_space(routing)
    eig_output, F = top_space(output)
    matched = [np.linalg.qr(rng.normal(size=(D,RANK)))[0] for _ in range(RANDOM_BASES)]
    base = readout(net, layer, test)
    unchanged = readout(net, layer, test, torch.zeros(D, dtype=torch.double), route_only=True)
    for earlier, later in zip(base, unchanged, strict=True):
        np.testing.assert_array_equal(earlier, later)
    traces = {name:directions_response(net, layer, test, labels, base, space)
              for name,space in (("route_fisher",[R]),("output_fisher",[F]),("random",matched))}
    if float(bank.gate.scale.detach()) == 0:
        assert all(not np.asarray(result["route_only"]["predictive_kl"]).any() for result in traces.values())
    return {
        "bank_gate":float(bank.gate.scale.detach()), "route_spectrum":eig_router, "predictive_spectrum":eig_output,
        "top_space_overlap":float(np.square(F.T@R).sum()/RANK),
        "matched_random_overlaps":[float(np.square(F.T@rand).sum()/RANK) for rand in matched],
        "expected_random_overlap":RANK/D,
        "output_fisher_trace_fraction_in_route_space":float(np.trace(R.T@output@R)/np.trace(output)),
        "same_norm_probe_receipts":traces,
    }


def run(work, fits, arm, seed):
    torch.set_num_threads(1)
    lock_path = work/"manifest.json"
    lock = read(lock_path)
    assert lock["protocol"] == PROTOCOL and lock["parent_manifest_sha256"] == file_hash(fits/"manifest.json")
    assert all(file_hash(ROOT/name) == stamp for name, stamp in lock["sources"].items())
    boxes = {}
    for split in SPLITS:
        boxes[split], stamp = panels(split)
        assert stamp == lock["panel_sha256"][split]
    key = f"{arm}-{seed}"
    locked = lock["checkpoints"][key]
    match = fits/key
    assert file_hash(match/"outcome.json") == locked["fit_receipt_sha256"]
    net = model(seed,arm,"cpu").double().requires_grad_(False)
    results = {}
    for age in AGES:
        snapshot = match/f"{age}.pt"
        assert file_hash(snapshot) == locked["snapshots"][str(age)]
        net.load_state_dict(torch.load(snapshot,weights_only=True,map_location="cpu")["model"])
        for layer, (t, task) in product(range(len(net.blocks)), enumerate(TASK_NAMES)):
            development = boxes["development"][task][0]
            test, labels = boxes["test"][task]
            rng = np.random.default_rng(np.random.SeedSequence([1027157,seed,age,layer,t]))
            results[f"{age}-{layer}-{task}"] = case(net, layer, development, test, labels, rng)
    write_json(work/f"ld-route-predictive-{key}.json", {
        "protocol":PROTOCOL, "manifest_sha256":file_hash(lock_path), "arm":arm, "seed":seed, "data":results,
    })


def summarize(work, out):
    manifest = work/"manifest.json"
    lock, stamp = read(manifest), file_hash(manifest)
    assert lock["protocol"] == PROTOCOL and lock["primary"] == PRIMARY
    signed = {"manifest":stamp}
    data = {}
    for arm, seed in product(ARMS, SEEDS):
        path = work/f"ld-route-predictive-{arm}-{seed}.json"
        signed[path.stem] = file_hash(path)
        row = read(path)
        assert (row["protocol"], row["manifest_sha256"], row["arm"], row["seed"]) == (PROTOCOL, stamp, arm, seed)
        data[arm,seed] = row["data"]
    cases = {}
    metrics_to_sum = ("route_set_changed", "route_total_variation", "predictive_kl", "gold_nll_delta")
    for arm, age, layer, task in product(ARMS, AGES, (0,1), TASK_NAMES):
        tag = f"{age}-{layer}-{task}"
        groups = [data[arm,seed][tag] for seed in SEEDS]
        effects = {}
        for path, direction, metric in product(("route_only","full_hidden"), ("route_fisher","output_fisher","random"), metrics_to_sum):
            scores = np.asarray([r["same_norm_probe_receipts"][direction][path][metric] for r in groups])
            assert scores.shape == (len(SEEDS), SPLITS["test"][2]) and np.isfinite(scores).all()
            effects[path,direction,metric] = scores
        averages = {path:{direction:{metric:float(effects[path,direction,metric].mean()) for metric in metrics_to_sum}
                          for direction in ("route_fisher","output_fisher","random")}
                    for path in ("route_only","full_hidden")}
        delta = effects["route_only","route_fisher","predictive_kl"]-effects["route_only","random","predictive_kl"]
        cases[f"{arm}-{tag}"] = {
            "paired_kl_route_fisher_minus_random_under_router_only":paired_intervals(delta,1027161),
            "averages":averages,
            "gates_by_seed":[r["bank_gate"] for r in groups],
            "overlap_by_seed":[r["top_space_overlap"] for r in groups],
            "random_overlap_by_seed":[float(np.mean(r["matched_random_overlaps"])) for r in groups],
            "expected_random_overlap":RANK/D,
            "output_fisher_trace_fraction_in_route_space_by_seed":[r["output_fisher_trace_fraction_in_route_space"] for r in groups],
        }
    primary_row = cases[f'{PRIMARY["arm"]}-{PRIMARY["age"]}-{PRIMARY["layer"]}-{PRIMARY["task"]}']
    effect = primary_row["paired_kl_route_fisher_minus_random_under_router_only"]
    tests = {
        "absolute_kl_increase":effect["delta"]>=PRIMARY["min_incremental_route_kl"],
        "positive_paired_interval":effect["paired_seed_and_episode_interval"][0]>0,
        "favorable_seed_count":sum(d>0 for d in effect["per_seed"])>=PRIMARY["min_favorable_seeds"],
    }
    write_json(out,{
        "protocol":PROTOCOL+"-summary", "manifest_sha256":stamp, "raw_sha256":signed, "primary":{**tests,"passed":all(tests.values())},
        "metric_fixture":lock["metric_fixture"], "cases":cases,
        "limits":"conditional route Fisher ignores hard support switches. Intervention re-routes and separately measures set changes. "
                 "The frozen checkpoint analysis measures predictive sensitivity and not improved retrieval.",
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze","run","summary"))
    p.add_argument("work", type=Path)
    p.add_argument("--fits", type=Path)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.phase == "freeze":
        freeze(a.work,a.fits)
    elif a.phase == "run":
        run(a.work,a.fits,a.arm,a.seed)
    else:
        summarize(a.work,a.out)
