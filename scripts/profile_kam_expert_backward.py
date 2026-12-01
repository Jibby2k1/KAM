#!/usr/bin/env python3
"""Compare equivalent vector-bank reads in a pinned L4 graph-training replay."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from types import MethodType

import numpy as np
import torch
from torch.autograd import DeviceType
from torch.nn.functional import cross_entropy
from torch.profiler import ProfilerActivity, profile

from kam.memory.experts import VectorExperts
from kam.memory.interface import RouteResult
from kam_mixed_capability_acquisition import BANK, D, LONG_WIDTH
import profile_kam_mixed_train_launch as prior

PROTOCOL = "kam-ld00-vector-bank-backward-v1"
ROOT = prior.ROOT
ARMS = ("advanced", "index_select", "scatter_mm", "T1", "advanced_repeat")
OPERATORS = ARMS[:3]
PRECISIONS = ("highest", "high")
WIDTHS = (prior.WIDTH, LONG_WIDTH)
PANEL = 512
FIT_TOLERANCE = {"max_logprob_error": .001, "minimum_agreement": .995, "max_nll_delta": .001}
SPEED_FLOOR = .10
MICRO_REPLAYS = 80
TRACE_REPLAYS = 8


def read(path):
    return json.loads(path.read_text())


def bank_read(bank, query, route, operator):
    if operator == "advanced":
        return VectorExperts.forward(bank, query, route)
    if operator == "index_select":
        selected = bank.values.index_select(0, route.indices.reshape(-1))
        values = selected.reshape(*route.indices.shape, bank.values.shape[-1])
        return (route.weights.unsqueeze(-1) * values).sum(dim=1)
    weights = route.weights.new_zeros((route.weights.size(0), bank.values.size(0)))
    return weights.scatter_add(1, route.indices, route.weights) @ bank.values


def make(seed, arm, device):
    net = prior.model(seed, "T1" if arm == "T1" else "K1", device)
    for layer in net.memory_layers:
        layer.router.validate_generated_indices = False
        if arm in ("index_select", "scatter_mm"):
            def forward(bank, query, route):
                return bank_read(bank, query, route, arm)
            layer.experts.forward = MethodType(forward, layer.experts)
    return net


def fixture_inputs(n, device, dtype):
    g = torch.Generator().manual_seed(958703)
    diverse = torch.randn(n, BANK, generator=g).topk(4).indices
    hot = diverse.clone()
    hot[:, 0] = 0
    hot[:, 1:] = torch.randn(n, BANK - 1, generator=g).topk(3).indices + 1
    repeated = hot.clone()
    repeated[:, [1, 2]] = 0
    val = torch.randn(BANK, D, dtype=torch.float64, generator=g) * .2
    cotangent = torch.randn(n, D, dtype=torch.float64, generator=g)
    for layout, ids in (("diverse", diverse), ("hot", hot), ("repeated-hot", repeated)):
        scale = 1. if layout == "diverse" else 9.
        weights = (scale * torch.randn(n, 4, dtype=torch.float64, generator=g)).softmax(-1)
        yield layout, ids.to(device), *(x.to(device=device, dtype=dtype) for x in (val, weights, cotangent))


def fixture_fn(ids, val, weights, cotangent, operator):
    bank = VectorExperts(BANK, D)
    bank.values = torch.nn.Parameter(val.clone())
    weights = weights.detach().clone().requires_grad_(True)
    route = RouteResult(ids, weights, weights, BANK)
    return lambda: outputs(bank, route, cotangent, operator)


def outputs(bank, route, cotangent, operator):
    out = bank_read(bank, None, route, operator)
    return out, *torch.autograd.grad(out, (bank.values, route.weights), cotangent)


def discrepancy(test, target):
    target = target.detach().double()
    delta = test.detach().double() - target
    return {"max_abs": float(delta.abs().max()),
            "relative_l2": float(delta.norm()/target.norm().clamp_min(1e-24))}


def micro_timing(run):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    for _ in range(MICRO_REPLAYS):
        graph.replay()
    end.record()
    end.synchronize()
    ms = begin.elapsed_time(end)/MICRO_REPLAYS
    assert all(torch.isfinite(t).all() for t in captured)
    kernels = {}
    try:
        with profile(activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA)) as trace:
            for _ in range(TRACE_REPLAYS):
                graph.replay()
            torch.cuda.synchronize()
        for event in trace.events():
            if event.device_type == DeviceType.CUDA:
                kernels[event.name] = kernels.get(event.name, 0.) + event.device_time_total/TRACE_REPLAYS
    except (RuntimeError, AssertionError) as error:
        return {"unprofiled_ms": ms, "trace_status": "error", "trace_error": str(error)[:500]}
    return {"unprofiled_ms": ms, "trace_status": "device_activity" if kernels else "no_device_activity",
            "trace_device_us_per_replay_by_kernel": kernels}


def fixture(device, precision, micro):
    torch.set_float32_matmul_precision(precision)
    result = {}
    n = prior.STEP_BATCH*prior.WIDTH
    for dtype in (torch.float64, torch.float32):
        key = str(dtype).split(".")[-1]
        limit = (1e-11 if dtype == torch.float64 else
                 4e-3 if precision == "high" else 2e-4)
        result[key] = {}
        for layout, ids, val, weights, cotangent in fixture_inputs(n, device, dtype):
            target = fixture_fn(ids, val.double(), weights.double(), cotangent.double(), "advanced")()
            errors = {}
            for operator in OPERATORS:
                run = fixture_fn(ids, val, weights, cotangent, operator)
                got = run()
                stats = {label: discrepancy(a, b) for label, a, b in
                         zip(("forward", "value_gradient", "route_weight_gradient"), got, target, strict=True)}
                assert all(r["relative_l2"] <= limit for r in stats.values()), (key, layout, operator, stats)
                errors[operator] = stats
                if micro and dtype == torch.float32:
                    errors[operator]["isolated_operator"] = micro_timing(run)
            count = torch.bincount(ids.flatten(), minlength=BANK)
            result[key][layout] = {"relative_l2_gate": limit, "checked": errors,
                                   "maximum_hits_for_one_support": int(count.max()),
                                   "total_route_ids": int(ids.numel())}
    return result


def source_hashes():
    files = {ROOT / name for name in prior.SOURCES}
    files.update((ROOT / "kam").rglob("*.py"))
    files.update((Path(__file__).resolve(), ROOT / "slurm/mixed_expert_backward.sbatch"))
    for module in list(sys.modules.values()):
        source = getattr(module, "__file__", None)
        if source is not None and Path(source).is_relative_to(ROOT / "scripts"):
            files.add(Path(source))
    return {str(p.relative_to(ROOT)): prior.file_hash(p) for p in sorted(files)}


def quality_data(device=None):
    draws, pins = {}, {}
    for w in WIDTHS:
        cases = prior.generate(958711, 6653, PANEL, w)
        pins[str(w)] = {t: prior.bundle_hash(*r) for t, r in zip(prior.TASKS, cases, strict=True)}
        if device is not None:
            draws[str(w)] = [[torch.as_tensor(x, dtype=torch.long, device=device) for x in r] for r in cases]
    return pins, draws


def freeze(work, preceding):
    old = read(preceding)
    assert old["protocol"] == prior.PROTOCOL and tuple(old["seeds"]) == prior.SEEDS
    assert all(prior.file_hash(ROOT / f) == h for f,h in old["sources"].items())
    work.mkdir(parents=True, exist_ok=True)
    prior.write_json(work / "manifest.json", {
        "protocol": PROTOCOL, "sources": source_hashes(), "training_manifest_sha256": prior.file_hash(preceding),
        "seeds": prior.SEEDS, "arms": ARMS, "FP32_matmul_precision": PRECISIONS,
        "source_training_updates": prior.STEPS, "source_training_warmup_updates": prior.WARMUP,
        "quality_hashes": quality_data()[0], "quality_fit_gate": FIT_TOLERANCE,
        "practical_median_graph_wall_time_reduction": SPEED_FLOOR,
        "minimum_direction_agreement": 3,
        "expert_fixture_scope": {"tokens": prior.STEP_BATCH*prior.WIDTH, "support_rows": BANK,
                                 "value_width": D, "top_k": 4, "micro_replays": MICRO_REPLAYS,
                                 "trace_replays": TRACE_REPLAYS, "source_dtypes": ["float32", "float64"]},
        "primary": "FP32 highest precision, paired same-seed alternative versus advanced K1 graph training",
        "secondary": "high precision and widened T1 comparator, at the same update and label budgets",
        "kernel_attribution": "isolated read and backward on fixed route fixtures; trace sums separate from unprofiled fit loop",
        "matched_scope": "only vector retrieval expression differs within K1; T1 has widened feed-forward layers",
    })


def preflight(work, preceding):
    path = work / "manifest.json"
    lock = read(path)
    assert lock["protocol"] == PROTOCOL and lock["training_manifest_sha256"] == prior.file_hash(preceding)
    assert all(prior.file_hash(ROOT / f) == h for f,h in lock["sources"].items())
    return path, lock


def heldout(net, panels):
    scores, logp = {}, {}
    with torch.inference_mode():
        for width, cases in panels.items():
            blocks = []
            scores[width] = {}
            for task, (tokens, labels) in zip(prior.TASKS, cases, strict=True):
                p = torch.cat([net(b)[:, -1, :prior.OPTIONS].float().log_softmax(-1) for b in tokens.split(64)])
                blocks.append(p.cpu().numpy())
                scores[width][task] = {"accuracy": float((p.argmax(-1) == labels).float().mean()),
                                       "nll": float(-p.gather(1, labels[:,None]).mean())}
            logp[width] = np.stack(blocks)
    return scores, logp


def fit(work, preceding, seed, precision, arm):
    path, lock = preflight(work, preceding)
    assert torch.cuda.get_device_name() == "NVIDIA L4"
    torch.set_float32_matmul_precision(precision)
    (x, y), old_holdout = prior.data_for(seed, read(preceding), "cuda")
    del old_holdout
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    data_bytes = torch.cuda.memory_allocated()
    net = make(seed, arm, "cuda")
    assert {p.dtype for p in net.parameters()} == {torch.float32}
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01, fused=True, capturable=True)

    def train(tokens, labels):
        opt.zero_grad(set_to_none=True)
        cross_entropy(net(tokens)[:, -1, :prior.OPTIONS], labels).backward()
        opt.step()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for step in range(prior.WARMUP):
            train(x[step], y[step])
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    start = perf_counter()
    token_stage, label_stage = x[prior.WARMUP].clone(), y[prior.WARMUP].clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        train(token_stage, label_stage)
    torch.cuda.synchronize()
    setup_seconds = perf_counter() - start
    setup_peak = torch.cuda.max_memory_allocated()
    assert {int(st["step"]) for st in opt.state.values()} == {prior.WARMUP}
    torch.cuda.reset_peak_memory_stats()
    began, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    began.record()
    start = perf_counter()
    for step in range(prior.WARMUP, prior.STEPS):
        token_stage.copy_(x[step])
        label_stage.copy_(y[step])
        graph.replay()
    end.record()
    end.synchronize()
    elapsed = perf_counter() - start
    loop_ms = began.elapsed_time(end)
    loop_peak = torch.cuda.max_memory_allocated()
    assert {int(st["step"]) for st in opt.state.values()} == {prior.STEPS}
    pins, panels = quality_data("cuda")
    assert lock["quality_hashes"] == pins
    scores, logp = heldout(net, panels)
    prefix = work / f"expert-backward-{seed}-{precision}-{arm}"
    np.savez_compressed(prefix.with_suffix(".npz"), **logp)
    prior.write_json(prefix.with_suffix(".json"), {
        "protocol": PROTOCOL, "manifest_sha256": prior.file_hash(path), "seed": seed, "arm": arm,
        "FP32_matmul_precision": precision, "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
        "cuda": str(torch.version.cuda), "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "parameters": sum(p.numel() for p in net.parameters()), "optimizer_updates": prior.STEPS,
        "timed_updates": prior.STEPS - prior.WARMUP, "input_bytes": data_bytes, "setup_seconds": setup_seconds,
        "setup_peak_bytes": setup_peak, "loop_peak_bytes": loop_peak,
        "cuda_stream_ms": loop_ms, "wall_seconds": elapsed, "quality": scores,
        "logprob_sha256": prior.file_hash(prefix.with_suffix(".npz")),
    })


def summarize(work, output):
    result = {}
    for precision in PRECISIONS:
        paired = {operator: [] for operator in ARMS[1:]}
        for seed in prior.SEEDS:
            def get(arm):
                prefix = work / f"expert-backward-{seed}-{precision}-{arm}"
                row = read(prefix.with_suffix(".json"))
                assert row["manifest_sha256"] == prior.file_hash(work / "manifest.json")
                assert (row["seed"], row["arm"], row["FP32_matmul_precision"]) == (seed, arm, precision)
                assert row["logprob_sha256"] == prior.file_hash(prefix.with_suffix(".npz"))
                with np.load(prefix.with_suffix(".npz")) as features:
                    return row, dict(features.items())
            ref, ref_logp = get("advanced")
            for arm in list(paired):
                alt, alt_logp = get(arm)
                assert alt["timed_updates"] == ref["timed_updates"] and alt["input_bytes"] == ref["input_bytes"]
                quality = {}
                for width in ref_logp:
                    a, b = alt_logp[width], ref_logp[width]
                    quality[width] = {
                        "max_logprob_error": float(np.max(np.abs(a-b))),
                        "minimum_agreement": float(np.min(np.mean(a.argmax(-1)==b.argmax(-1), axis=1))),
                        "max_nll_delta": max(abs(alt["quality"][width][task]["nll"] - row["nll"])
                                             for task, row in ref["quality"][width].items()),
                        "quality": alt["quality"][width], "advanced_quality": ref["quality"][width],
                    }
                passes = all(q["max_logprob_error"] <= FIT_TOLERANCE["max_logprob_error"]
                             and q["minimum_agreement"] >= FIT_TOLERANCE["minimum_agreement"]
                             and q["max_nll_delta"] <= FIT_TOLERANCE["max_nll_delta"] for q in quality.values())
                paired[arm].append({
                    "seed": seed, "quality": quality, "quality_numerical_gate": passes if arm != "T1" else None,
                    "advanced_wall_ms_per_update": ref["wall_seconds"]*1000/ref["timed_updates"],
                    "wall_ms_per_update": alt["wall_seconds"]*1000/alt["timed_updates"],
                    "fractional_wall_reduction": 1-alt["wall_seconds"]/ref["wall_seconds"],
                    "fractional_stream_reduction": 1-alt["cuda_stream_ms"]/ref["cuda_stream_ms"],
                    "allocated_peak_bytes_delta": max(alt["setup_peak_bytes"], alt["loop_peak_bytes"])
                    - max(ref["setup_peak_bytes"], ref["loop_peak_bytes"]),
                })
        result[precision] = {}
        for arm, rows in paired.items():
            effect = median(r["fractional_wall_reduction"] for r in rows)
            entry = {"paired": rows, "median_wall_reduction": effect}
            if arm in OPERATORS[1:]:
                entry["numerical_gate_all_seeds"] = all(r["quality_numerical_gate"] for r in rows)
                entry["practical_speed_gate"] = (effect >= SPEED_FLOOR
                                                 and all(r["fractional_wall_reduction"] > 0 for r in rows))
                entry["both_gates_passed"] = entry["numerical_gate_all_seeds"] and entry["practical_speed_gate"]
                entry["median_wall_ratio_to_widened_T1"] = median(
                    a["wall_ms_per_update"]/b["wall_ms_per_update"]
                    for a, b in zip(rows, paired["T1"], strict=True)
                )
            result[precision][arm] = entry
    prior.write_json(output, {"protocol": PROTOCOL, "manifest_sha256": prior.file_hash(work / "manifest.json"),
                              "compared_to_advanced": result})


def smoke(work, preceding, device, precision, with_micro):
    path, lock = preflight(work, preceding)
    if device == "cuda":
        assert torch.cuda.get_device_name() == "NVIDIA L4"
    observed = fixture(device, precision, with_micro)
    fit_errors = {}
    if device == "cpu":
        seed = prior.SEEDS[0]
        bunch = prior.generate(seed, 6655, 2, prior.WIDTH)
        x, y = [torch.tensor(np.concatenate([part[i] for part in bunch]), dtype=torch.long) for i in (0, 1)]
        states = {}
        for arm in ARMS[:-1]:
            net = make(seed, arm, "cpu")
            opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
            for _ in range(4):
                opt.zero_grad(set_to_none=True)
                cross_entropy(net(x)[:, -1, :prior.OPTIONS], y).backward()
                opt.step()
            states[arm] = net(x).detach()
        for arm in OPERATORS[1:]:
            torch.testing.assert_close(states[arm], states["advanced"], atol=2e-5, rtol=2e-5)
            fit_errors[arm] = discrepancy(states[arm], states["advanced"])
        assert lock["quality_hashes"] == quality_data()[0]
    prior.write_json(work / f"fixture-{device}-{precision}.json", {
        "protocol": PROTOCOL, "manifest_sha256": prior.file_hash(path), "torch": str(torch.__version__),
        "precision": precision, "fixture": observed, "cpu_four_update_logit_errors": fit_errors,
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("freeze", "smoke", "fit", "summary"))
    cli.add_argument("work", type=Path)
    cli.add_argument("--prior", type=Path)
    cli.add_argument("--seed", type=int, choices=prior.SEEDS)
    cli.add_argument("--arm", choices=ARMS)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--precision", choices=PRECISIONS, default="highest")
    cli.add_argument("--micro", action="store_true")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.phase == "freeze":
        freeze(args.work, args.prior)
    elif args.phase == "smoke":
        smoke(args.work, args.prior, args.device, args.precision, args.micro)
    elif args.phase == "fit":
        fit(args.work, args.prior, args.seed, args.precision, args.arm)
    else:
        summarize(args.work, args.output)
