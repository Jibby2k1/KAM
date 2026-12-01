#!/usr/bin/env python3
"""Measure isolated allocator peaks and trace one paired round of training operators."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.autograd import DeviceType
from torch.nn.functional import cross_entropy
from torch.profiler import ProfilerActivity, profile, record_function

from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read
import profile_kam_mixed_train_launch as original

PROTOCOL = "kam-ld00-mixed-train-operators-v1"
ARMS = ("T1", "K1")
MODES = ("eager", "graph")
CASES = tuple(product(ARMS, MODES))
TRACE_UPDATES = 16
GPU = "NVIDIA L4"
SOURCE = ("scripts/" + Path(__file__).name, Path(__file__).resolve())


def source_hashes():
    return {name: original.file_hash(original.ROOT / name) for name in original.SOURCES} | {
        SOURCE[0]: original.file_hash(SOURCE[1])}


def freeze(work, parent):
    source = read(parent)
    assert source["protocol"] == original.PROTOCOL and tuple(source["seeds"]) == original.SEEDS
    assert all(original.file_hash(original.ROOT / name) == stamp for name, stamp in source["sources"].items())
    work.mkdir(parents=True, exist_ok=True)
    write_json(work / "ld-mixed-train-operators-manifest.json", {
        "protocol": PROTOCOL,
        "prior_manifest_sha256": original.file_hash(parent),
        "source_sha256": source_hashes(),
        "seeds": original.SEEDS, "cases": CASES, "trace_updates": TRACE_UPDATES,
        "memory_policy": "one fresh OS process per seed and case, resident inputs shared in size only; "
                         "count setup separately and exclude evaluation and profiler from training peaks",
        "timing_policy": "match prior timing, steady loop excludes graph setup and includes staging copies",
        "attribution_policy": "nearest explicit CPU scope; backward sequence links when unique; graph transfer "
                              "requires the same kernel name and call count in eager and replay and one eager scope",
        "eager_index_policy": "no host range check for internally generated exact top-k indices",
        "primary": "paired process-isolated graph peak K1 minus T1, and replay device-kernel duration by eligible scope",
    })


def memory():
    return {"allocated": torch.cuda.memory_allocated(), "reserved": torch.cuda.memory_reserved(),
            "peak_allocated": torch.cuda.max_memory_allocated(), "peak_reserved": torch.cuda.max_memory_reserved()}


@contextmanager
def named_modules(net, enabled):
    scopes = []
    if enabled:
        scopes += [(net.token_embedding, "embedding"), (net.final_norm, "normalization"), (net.lm_head, "readout")]
        for block in net.blocks:
            scopes += [(block, "decoder_block"), (block.attn, "attention"), (block.ff, "ffn")]
        for bank in net.memory_layers:
            scopes += [(bank, "bank_other"), (bank.router, "bank_routing"), (bank.experts, "bank_values"),
                       (bank.gate, "bank_gate")]
    saved = []
    for module, stage in scopes:
        forward = module.forward
        saved.append((module, forward))

        def wrapped(*args, _stage=stage, _forward=forward, **kwargs):
            with record_function("kam:" + _stage):
                return _forward(*args, **kwargs)

        module.forward = wrapped
    try:
        yield
    finally:
        for module, forward in saved:
            module.forward = forward


def cpu_scope(event):
    while event is not None:
        if event.name.startswith("kam:"):
            return event.name[4:]
        event = event.cpu_parent
    return None


def collect_trace(net, perform, enabled):
    try:
        torch.cuda.synchronize()
        with named_modules(net, enabled), profile(activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA)) as trace:
            for step in range(TRACE_UPDATES):
                perform(step, traced=enabled)
            torch.cuda.synchronize()
        events = trace.events()
    except (RuntimeError, AssertionError) as error:
        return {"status": "profiler_error", "reason": str(error)[:1000]}

    forward_scope = defaultdict(set)
    for event in events:
        if event.device_type != DeviceType.CPU or event.sequence_nr < 0:
            continue
        scope = cpu_scope(event)
        if scope and scope not in ("backward", "optimizer", "forward"):
            forward_scope[event.sequence_nr].add(scope)

    device_us, device_count = Counter(), Counter()
    scope_us, scope_count = defaultdict(Counter), defaultdict(Counter)
    for event in events:
        if event.device_type == DeviceType.CUDA:
            device_count[event.name] += 1
            device_us[event.name] += event.device_time_total
            continue
        if not enabled or event.device_type != DeviceType.CPU or event.is_async or not event.kernels:
            continue
        scope = cpu_scope(event) or "unscoped"
        if scope == "backward":
            linked = event
            while linked is not None:
                candidates = forward_scope.get(linked.sequence_nr, ())
                if len(candidates) == 1:
                    scope = "backward_" + next(iter(candidates))
                    break
                linked = linked.cpu_parent
        for kernel in event.kernels:
            scope_us[scope][kernel.name] += kernel.duration
            scope_count[scope][kernel.name] += 1

    return {
        "status": "device_activity" if device_count else "no_device_activity",
        "updates": TRACE_UPDATES, "device_us": dict(device_us), "device_count": dict(device_count),
        "scope_us": {scope: dict(kernels) for scope, kernels in scope_us.items()},
        "scope_count": {scope: dict(kernels) for scope, kernels in scope_count.items()},
    }


def preflight(work, parent):
    path = work / "ld-mixed-train-operators-manifest.json"
    lock = read(path)
    assert lock["protocol"] == PROTOCOL and original.file_hash(parent) == lock["prior_manifest_sha256"]
    assert lock["source_sha256"] == source_hashes()
    return path, read(parent)


def run(work, parent, seed, arm, mode, traced):
    path, plan = preflight(work, parent)
    assert torch.cuda.get_device_name() == GPU
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    (x, y), held = original.data_for(seed, plan, "cuda")
    torch.cuda.synchronize()
    data_resident = memory()
    torch.cuda.reset_peak_memory_stats()
    net = original.model(seed, arm, "cuda")
    for bank in net.memory_layers:
        bank.router.validate_generated_indices = False
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01, fused=True, capturable=True)

    def step(tokens, labels, traced=False):
        opt.zero_grad(set_to_none=True)
        if traced:
            with record_function("kam:forward"):
                loss = cross_entropy(net(tokens)[:, -1, :original.OPTIONS], labels)
            with record_function("kam:backward"):
                loss.backward()
            with record_function("kam:optimizer"):
                opt.step()
        else:
            cross_entropy(net(tokens)[:, -1, :original.OPTIONS], labels).backward()
            opt.step()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i in range(original.WARMUP):
            step(x[i], y[i])
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    if mode == "graph":
        staged_x = x[original.WARMUP].clone()
        staged_y = y[original.WARMUP].clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step(staged_x, staged_y)
        torch.cuda.synchronize()

        def perform(index, traced=False):
            staged_x.copy_(x[index])
            staged_y.copy_(y[index])
            graph.replay()
    else:
        def perform(index, traced=False):
            step(x[index], y[index], traced=traced)

    setup_memory = memory()
    assert {int(value["step"]) for value in opt.state.values()} == {original.WARMUP}
    torch.cuda.reset_peak_memory_stats()
    began, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    began.record()
    start = perf_counter()
    for i in range(original.WARMUP, original.STEPS):
        perform(i)
    end.record()
    torch.cuda.synchronize()
    wall_s = perf_counter() - start
    loop_ms = began.elapsed_time(end)
    loop_memory = memory()
    assert {int(value["step"]) for value in opt.state.values()} == {original.STEPS}
    with torch.inference_mode():
        logits = torch.cat([net(b)[:, -1, :original.OPTIONS] for b in held[0].split(64)]).float()
        p = logits.log_softmax(-1)
        heldout = {"logprob_sha256": sha256(p.cpu().numpy().tobytes()).hexdigest(),
                   "accuracy": float((logits.argmax(-1) == held[1]).float().mean()),
                   "nll": float(cross_entropy(logits, held[1]))}
    profiling = collect_trace(net, perform, mode == "eager") if traced else None
    prefix = "ld-mixed-operators-trace" if traced else "ld-mixed-operators"
    write_json(work / f"{prefix}-{seed}-{arm}-{mode}.json", {
        "protocol": PROTOCOL, "manifest_sha256": original.file_hash(path),
        "seed": seed, "arm": arm, "mode": mode, "gpu": GPU, "torch": str(torch.__version__),
        "heldout": heldout, "memory": {"data_resident": data_resident, "setup": setup_memory, "loop": loop_memory},
        "timed_updates": original.STEPS-original.WARMUP, "wall_seconds": wall_s, "cuda_stream_ms": loop_ms,
        "trace": profiling,
    })


def trace_scores(eager, graph):
    if eager["status"] != "device_activity" or graph["status"] != "device_activity":
        return {"status": "paired_device_activity_unavailable",
                "eager_status": eager["status"], "graph_status": graph["status"]}
    labels = defaultdict(Counter)
    for scope, counted in eager["scope_count"].items():
        for kernel, count in counted.items():
            labels[kernel][scope] += count

    captured = Counter()
    eligible = {}
    for kernel, duration in graph["device_us"].items():
        counts = labels[kernel]
        graph_count = graph["device_count"][kernel]
        if (len(counts) == 1 and sum(counts.values()) == graph_count == eager["device_count"].get(kernel)
                and "unscoped" not in counts):
            stage = next(iter(counts))
            eligible[kernel] = stage
            captured[stage] += duration / graph["updates"]
        else:
            captured["unassigned"] += duration / graph["updates"]
    return {
        "status": "paired_device_activity",
        "eager_device_us_per_update": sum(eager["device_us"].values()) / eager["updates"],
        "graph_device_us_per_update": sum(graph["device_us"].values()) / graph["updates"],
        "graph_device_events_per_update": sum(graph["device_count"].values()) / graph["updates"],
        "eager_device_events_per_update": sum(eager["device_count"].values()) / eager["updates"],
        "graph_strict_scope_us_per_update": dict(captured),
        "eager_linked_scope_us_per_update": {scope:sum(values.values())/eager["updates"]
                                           for scope, values in eager["scope_us"].items()},
        "graph_strict_scope_by_kernel": eligible,
    }


def summary(work, out):
    manifest = work / "ld-mixed-train-operators-manifest.json"
    sig = original.file_hash(manifest)
    lock = read(manifest)
    assert lock["protocol"] == PROTOCOL
    pins = {manifest.stem: sig}
    trials = {}
    comparisons = {}
    for seed in original.SEEDS:
        records = {}
        for arm, mode in CASES:
            result = work / f"ld-mixed-operators-{seed}-{arm}-{mode}.json"
            row = read(result)
            assert (row["manifest_sha256"], row["seed"], row["arm"], row["mode"]) == (sig, seed, arm, mode)
            assert row["timed_updates"] == original.STEPS-original.WARMUP and row["gpu"] == GPU
            pins[result.stem] = original.file_hash(result)
            trace_file = work / f"ld-mixed-operators-trace-{seed}-{arm}-{mode}.json"
            if trace_file.exists():
                trace = read(trace_file)
                assert (trace["manifest_sha256"], trace["seed"], trace["arm"], trace["mode"]) == (sig, seed, arm, mode)
                pins[trace_file.stem] = original.file_hash(trace_file)
                if trace["heldout"]["logprob_sha256"] == row["heldout"]["logprob_sha256"]:
                    row["trace"] = trace["trace"]
                else:
                    row["trace"] = {"status": "training_fidelity_gate_missed"}
            else:
                row["trace"] = {"status": "trace_worker_no_receipt"}
            records[arm, mode] = row
        values = {}
        comp = {}
        for arm in ARMS:
            pair = {m: records[arm, m] for m in MODES}
            values[arm] = {m: {
                "peak_allocated_bytes": max(pair[m]["memory"][phase]["peak_allocated"] for phase in ("setup", "loop")),
                "peak_reserved_bytes": max(pair[m]["memory"][phase]["peak_reserved"] for phase in ("setup", "loop")),
                "steady_peak_allocated_bytes": pair[m]["memory"]["loop"]["peak_allocated"],
                "input_allocated_bytes": pair[m]["memory"]["data_resident"]["allocated"],
                "loop_ms_per_update": pair[m]["cuda_stream_ms"]/pair[m]["timed_updates"],
                "trace_status": pair[m]["trace"]["status"],
            } for m in MODES}
            hashes = [row["heldout"]["logprob_sha256"] for row in pair.values()]
            comp[arm] = {"heldout_logprob_bitwise": len(set(hashes)) == 1,
                         "profile": trace_scores(pair["eager"]["trace"], pair["graph"]["trace"])}
        for mode in MODES:
            assert values["K1"][mode]["input_allocated_bytes"] == values["T1"][mode]["input_allocated_bytes"]
        comparisons[str(seed)] = {
            "allocated_K1_minus_T1_bytes": {m: values["K1"][m]["peak_allocated_bytes"] -
                                            values["T1"][m]["peak_allocated_bytes"] for m in MODES},
            "reserved_K1_minus_T1_bytes": {m: values["K1"][m]["peak_reserved_bytes"] -
                                           values["T1"][m]["peak_reserved_bytes"] for m in MODES},
            "K1_div_T1_loop_time": {m: values["K1"][m]["loop_ms_per_update"] /
                                   values["T1"][m]["loop_ms_per_update"] for m in MODES},
        }
        gt1, gk1 = (records[a, "graph"]["trace"] for a in ARMS)
        if gt1["status"] == gk1["status"] == "device_activity":
            unique = {k: v/gk1["updates"] for k, v in gk1["device_us"].items() if k not in gt1["device_us"]}
            gp = comp["K1"]["profile"]
            mapped = gp.get("graph_strict_scope_by_kernel", {})
            by_name_only = {k: v for k, v in unique.items() if k not in mapped or "bank_" not in mapped[k]}
            comparisons[str(seed)]["K1_only_graph_kernel_us_per_update"] = sum(unique.values())
            comparisons[str(seed)]["K1_only_strictly_bank_labelled_graph_kernel_us_per_update"] = sum(
                v for k, v in unique.items() if k not in by_name_only)
            comparisons[str(seed)]["K1_graph_device_us_minus_T1_per_update"] = (
                sum(gk1["device_us"].values())/gk1["updates"] - sum(gt1["device_us"].values())/gt1["updates"])
            comparisons[str(seed)]["top_K1_only_graph_kernels_us_per_update"] = dict(
                sorted(unique.items(), key=lambda row:row[1], reverse=True)[:15])
        trials[str(seed)] = {"allocator_and_time": values, "profiles": comp}
    write_json(out, {"protocol": PROTOCOL + "-summary", "raw_sha256": pins,
                     "cases": trials, "paired": comparisons,
                     "medians": {k:{m:median(row[k][m] for row in comparisons.values()) for m in MODES}
                                 for k in ("allocated_K1_minus_T1_bytes", "reserved_K1_minus_T1_bytes",
                                           "K1_div_T1_loop_time")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "preflight", "run", "summary"))
    parser.add_argument("work", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, choices=original.SEEDS)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze(args.work, args.prior)
    elif args.phase == "preflight":
        preflight(args.work, args.prior)
    elif args.phase == "run":
        run(args.work, args.prior, args.seed, args.arm, args.mode, args.trace)
    else:
        summary(args.work, args.out)
