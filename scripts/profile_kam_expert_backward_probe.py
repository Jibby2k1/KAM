#!/usr/bin/env python3
"""Time vector-bank forward/backward on frozen route fixtures with eager CUDA events."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile, record_function

from kam.memory.experts import VectorExperts
from kam.memory.interface import RouteResult
import profile_kam_expert_backward as fit

PROTOCOL = "kam-ld00-vector-bank-eager-operator-probe-v1"
BLOCKS = 5
STEPS = 96
WARMUP = 12
TRACE_STEPS = 20


def pinned(fit_lock):
    prior = fit.read(fit_lock)
    assert prior["protocol"] == fit.PROTOCOL
    assert all(fit.prior.file_hash(fit.ROOT / name) == h for name, h in prior["sources"].items())
    return {
        "protocol": PROTOCOL, "fit_manifest_sha256": fit.prior.file_hash(fit_lock),
        "sources": {name: fit.prior.file_hash(fit.ROOT / name) for name in
                    ("scripts/profile_kam_expert_backward_probe.py", "slurm/mixed_expert_backward_probe.sbatch")},
        "precisions": list(fit.PRECISIONS), "operators": list(fit.OPERATORS),
        "fit_fixture_scope": prior["expert_fixture_scope"],
        "timing": {"warmup_steps_per_cell": WARMUP, "timed_blocks": BLOCKS, "steps_per_block": STEPS,
                   "separate_profiler_steps": TRACE_STEPS,
                   "scope": "eager scalar forward and backward only; allocation and dispatch included"},
    }


def work_case(ids, val, weights, cotangent, operator):
    bank = VectorExperts(fit.BANK, fit.D)
    bank.values = torch.nn.Parameter(val.clone())
    weights = weights.detach().clone().requires_grad_(True)
    route = RouteResult(ids, weights, weights, fit.BANK)

    def step(traced=False):
        bank.values.grad = None
        weights.grad = None
        with record_function("fixture:forward") if traced else nullcontext():
            out = fit.bank_read(bank, None, route, operator)
            loss = (out * cotangent).sum()
        with record_function("fixture:backward") if traced else nullcontext():
            loss.backward()
        return out

    def check():
        out = step()
        return out, bank.values.grad, weights.grad

    return step, check


def errors(checked, reference, limit):
    outcome = {name: fit.discrepancy(got, target) for name, got, target in
               zip(("forward", "value_gradient", "route_weight_gradient"), checked, reference, strict=True)}
    assert all(q["relative_l2"] <= limit for q in outcome.values()), outcome
    return outcome


def sample_time(step):
    torch.cuda.synchronize()
    began, ended = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    began.record()
    start = perf_counter()
    for _ in range(STEPS):
        step()
    ended.record()
    ended.synchronize()
    return {"cuda_event_ms_per_iteration": began.elapsed_time(ended)/STEPS,
            "wall_ms_per_iteration": (perf_counter()-start)*1000/STEPS}


def host_scope(event):
    while event is not None:
        if event.name in ("fixture:forward", "fixture:backward"):
            return event.name.split(":")[-1]
        event = event.cpu_parent
    return "unscoped"


def kernel_trace(step):
    try:
        torch.cuda.synchronize()
        with profile(activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA)) as profiler:
            for _ in range(TRACE_STEPS):
                step(traced=True)
            torch.cuda.synchronize()
        events = profiler.events()
    except (RuntimeError, AssertionError) as error:
        return {"status": "profiler_error", "error": str(error)[:500]}
    device_us, device_calls = Counter(), Counter()
    linked_us, linked_calls = defaultdict(Counter), defaultdict(Counter)
    for event in events:
        if event.device_type == DeviceType.CUDA:
            device_us[event.name] += event.device_time_total / TRACE_STEPS
            device_calls[event.name] += 1 / TRACE_STEPS
        elif event.device_type == DeviceType.CPU and not event.is_async and event.kernels:
            scope = host_scope(event)
            for kernel in event.kernels:
                linked_us[scope][kernel.name] += kernel.duration / TRACE_STEPS
                linked_calls[scope][kernel.name] += 1 / TRACE_STEPS
    return {"status": "device_activity" if device_calls else "no_device_activity",
            "device_us_per_iteration": dict(device_us), "device_calls_per_iteration": dict(device_calls),
            "host_linked_kernel_us_per_iteration": {scope: dict(values) for scope, values in linked_us.items()},
            "host_linked_kernel_calls_per_iteration": {scope: dict(values) for scope, values in linked_calls.items()}}


def run(work, lock_path, device, precision):
    lock = work / "probe-lock.json"
    assert fit.read(lock) == pinned(lock_path)
    if device == "cuda":
        assert torch.cuda.get_device_name() == "NVIDIA L4"
    torch.set_float32_matmul_precision(precision)
    limit = 4e-3 if precision == "high" else 2e-4
    total = fit.prior.STEP_BATCH*fit.prior.WIDTH
    outcome = {}
    for row, (layout, ids, val, weights, cotangent) in enumerate(fit.fixture_inputs(total, device, torch.float32)):
        ref = work_case(ids, val.double(), weights.double(), cotangent.double(), "advanced")[1]()
        cases = {name: work_case(ids, val, weights, cotangent, name) for name in fit.OPERATORS}
        result = {name: {"vs_float64_advanced": errors(check(), ref, limit)} for name, (_, check) in cases.items()}
        if device == "cuda":
            timings = {name: [] for name in fit.OPERATORS}
            for step, _ in cases.values():
                for _ in range(WARMUP):
                    step()
            orders = []
            for block in range(BLOCKS):
                offset = (row + block + fit.PRECISIONS.index(precision)) % len(cases)
                order = fit.OPERATORS[offset:] + fit.OPERATORS[:offset]
                orders.append(order)
                for name in order:
                    timings[name].append(sample_time(cases[name][0]))
            for name in fit.OPERATORS:
                rows = timings[name]
                metrics = {metric: median(t[metric] for t in rows) for metric in rows[0]}
                result[name] |= {"unprofiled_blocks": rows, "unprofiled_medians": metrics,
                                 "trace": kernel_trace(cases[name][0])}
            result["block_order"] = orders
        outcome[layout] = result
    fit.prior.write_json(work / f"probe-{device}-{precision}.json", {
        "protocol": PROTOCOL, "probe_lock_sha256": fit.prior.file_hash(lock),
        "torch": str(torch.__version__), "device": device, "precision": precision,
        "fixture_relative_l2_gate": limit, "result": outcome,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "cuda": str(torch.version.cuda) if device == "cuda" else None,
        "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32 if device == "cuda" else None,
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("freeze", "run"))
    cli.add_argument("work", type=Path)
    cli.add_argument("--fit-manifest", type=Path, required=True)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--precision", choices=fit.PRECISIONS, default="highest")
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.phase == "freeze":
        args.work.mkdir(parents=True, exist_ok=True)
        fit.prior.write_json(args.work / "probe-lock.json", pinned(args.fit_manifest))
    else:
        run(args.work, args.fit_manifest, args.device, args.precision)
