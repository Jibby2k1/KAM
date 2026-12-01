#!/usr/bin/env python3
"""Factor the historical TinyStories route check and expert gather costs."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import median
from time import perf_counter
from types import MethodType

import torch
from torch.autograd import DeviceType
from torch.nn import functional as F
from torch.profiler import ProfilerActivity, profile, record_function

import profile_kam_tinystories_l4_pilot as pilot

PROTOCOL = "kam-ld00-tinystories-router-experts-v1"
ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("scripts/profile_kam_tinystories_bottlenecks.py", "slurm/tinystories_bottlenecks.sbatch")
SEED = 118031
WARM, BLOCKS, BLOCK_STEPS, TRACE_STEPS = 8, 3, 16, 1
FIT_STEPS = WARM + BLOCKS * BLOCK_STEPS
ARMS = {
    "advanced-checked": (False, False, False),
    "flat-unchecked": (True, True, False),
    "advanced-unchecked": (True, False, False),
    "flat-checked": (False, True, False),
    "requested-statistics-only": (False, False, True),
}
REFERENCE = "advanced-checked"
LAZY = "requested-statistics-only"
SPANS = ("router", "route-statistics", "expert", "loss-backward", "optimizer")


def lock_for(work, history):
    old_path = work / "pilot-manifest.json"
    summary_path = work / "pilot-summary.json"
    old = json.loads(old_path.read_bytes())
    summary = json.loads(summary_path.read_bytes())
    assert old["protocol"] == pilot.PROTOCOL and summary["gpu"] == "NVIDIA L4"
    assert summary["manifest_sha256"] == pilot.digest(old_path)
    assert all(pilot.digest(ROOT / src) == digest for src, digest in old["source_sha256"].items())
    assert pilot.history_files(history) == old["historical_source_sha256"]
    assert len(old["trials"][str(SEED)]["ordered_starts"]) > FIT_STEPS + TRACE_STEPS
    return {
        "protocol": PROTOCOL,
        "source_sha256": {name: pilot.digest(ROOT / name) for name in SOURCES},
        "pilot_manifest_sha256": pilot.digest(old_path),
        "pilot_summary_sha256": pilot.digest(summary_path),
        "historical_source_snapshot": old["historical_source_snapshot"],
        "train_corpus_sha256": old["corpus"]["train"][2],
        "seed": SEED,
        "pilot_seed_throughput": summary["seed_cells"][str(SEED)],
        "pilot_raw_training_windows_sha256": old["trials"][str(SEED)]["raw_training_windows_sha256"],
        "arms_in_order": list(ARMS),
        "arm_switches_in_order": ["skip_topk_range_check", "flat_value_gather", "requested_statistics_only"],
        "arm_settings": {name: list(flags) for name, flags in ARMS.items()},
        "warm_updates": WARM,
        "timing_blocks": BLOCKS,
        "updates_per_block": BLOCK_STEPS,
        "separate_profile_updates": TRACE_STEPS,
        "statistic_scopes": list(SPANS),
        "scope": "historical T-KAM-F, identical pilot bytes and seed, stock optimizer, training split only",
        "trace_scope": "one update after fidelity; separate from synchronized wall and CUDA-event timing",
        "guard": "skip only route min/max synchronization after exact top-k over all support columns",
    }, old["trials"][str(SEED)]


def exact_without_range_check(router, query, keys):
    from kam.memory.routers import RouteResult, pairwise_scores

    scores = pairwise_scores(query, keys, router.metric)
    if scores.ndim != 2 or scores.shape[-1] != keys.shape[0]:
        raise ValueError("exact router score columns must match supports")
    k = min(int(router.top_k), scores.shape[-1])
    if k < 1:
        raise ValueError("top_k must be positive")
    values, indices = torch.topk(scores, k=k, dim=-1)
    weights = torch.softmax(values / max(float(router.temperature), 1e-8), dim=-1)
    route = RouteResult(indices=indices.long(), weights=weights, scores=values, num_supports=keys.shape[0])
    if route.indices.ndim != 2 or route.weights.shape != route.indices.shape:
        raise ValueError("route indices and weights must both have shape [tokens, top_k]")
    if route.scores.shape != route.indices.shape:
        raise ValueError("route scores must have shape [tokens, top_k]")
    if route.indices.shape[0] != scores.shape[0]:
        raise ValueError("route token count does not match query token count")
    if route.indices.shape[1] != k:
        raise ValueError("route top_k does not match requested top_k")
    if route.indices.dtype != torch.long:
        raise ValueError("route indices must be int64")
    return route


def flat_value_read(experts, query, route):
    del query
    selected = experts.values.index_select(0, route.indices.reshape(-1))
    selected = selected.reshape(*route.indices.shape, experts.values.shape[-1])
    return (route.weights.unsqueeze(-1) * selected).sum(dim=1)


def requested_statistics_forward(layer):
    legacy_forward = layer.forward

    def forward(query, return_diagnostics=False):
        if return_diagnostics:
            return legacy_forward(query, return_diagnostics=True)
        shape = query.shape
        if query.ndim < 2 or query.shape[-1] != layer.config.d_model:
            raise ValueError("query must have shape [..., d_model]")
        flat = query.reshape(-1, query.shape[-1])
        route = layer.router(flat, layer.keys)
        return layer.gate(layer.retrieve(flat, route)).reshape(shape)

    return forward


def configure(net, skip_check, flat_gather, requested_statistics_only):
    from kam.memory.experts import VectorExperts
    from kam.memory.routers import ExactTopKRouter

    assert len(net.memory_layers) == 3
    for layer in net.memory_layers:
        assert type(layer.router) is ExactTopKRouter and type(layer.experts) is VectorExperts
        assert layer.router.top_k == 4 and layer.keys.shape[0] == 4096 and not layer.keys.requires_grad
        if skip_check:
            layer.router.forward = MethodType(exact_without_range_check, layer.router)
        if flat_gather:
            layer.experts.forward = MethodType(flat_value_read, layer.experts)
        if requested_statistics_only:
            assert not skip_check and not flat_gather
            layer.forward = requested_statistics_forward(layer)


@torch.no_grad()
def tensor_error(candidate, old):
    assert torch.isfinite(candidate).all() and torch.isfinite(old).all()
    change = candidate - old
    return {"exact": torch.equal(candidate, old), "max_abs": float(change.abs().max()),
            "rms": float(change.double().square().mean().sqrt())}


def fixture():
    from kam.memory.experts import VectorExperts
    from kam.memory.interface import RouteResult
    from kam.memory.routers import ExactTopKRouter

    gen = torch.Generator().manual_seed(SEED)
    query = torch.randn(32, 7, generator=gen, dtype=torch.float64)
    keys = torch.randn(23, 7, generator=gen, dtype=torch.float64)
    router = ExactTopKRouter(top_k=4)
    checked = router(query, keys)
    unchecked = exact_without_range_check(router, query, keys)
    assert all(torch.equal(getattr(checked, key), getattr(unchecked, key)) for key in ("indices", "weights", "scores"))
    # Reuse the same frequent support four hundred times to exercise accumulation.
    all_ids = torch.cat((checked.indices, torch.arange(4).repeat(400, 1)))
    weights = torch.rand(all_ids.shape, generator=gen, dtype=torch.float64, requires_grad=True)
    experts = VectorExperts(23, 7).double()
    route = RouteResult(all_ids, weights, weights.detach(), 23)
    advanced, flat = experts(query, route), flat_value_read(experts, query, route)
    upstream = torch.randn(advanced.shape, generator=gen, dtype=torch.float64)
    native_value, native_weights = torch.autograd.grad(advanced, (experts.values, weights), upstream)
    flat_value, flat_weights = torch.autograd.grad(flat, (experts.values, weights), upstream)
    assert torch.equal(advanced, flat) and torch.equal(flat_weights, native_weights)
    torch.testing.assert_close(flat_value, native_value, atol=1e-12, rtol=1e-12)
    return {"router_indices_weights_scores_equal": True, "expert_output": tensor_error(flat, advanced),
            "expert_value_adjoint": tensor_error(flat_value, native_value),
            "expert_route_weight_adjoint": tensor_error(flat_weights, native_weights)}


@torch.inference_mode()
def fingerprint(legacy, device, net, x, y):
    net.eval()
    supports = []
    handles = [layer.router.register_forward_hook(lambda _module, _args, output: supports.append(output))
               for layer in net.memory_layers]
    try:
        with legacy._autocast(device, "bf16"):
            logits = net(x)
    finally:
        for handle in handles:
            handle.remove()
        net.train()
    log_probs = logits.float().log_softmax(-1).cpu()
    assert torch.isfinite(log_probs).all() and len(supports) == 3
    labels = y.cpu()
    return {"log_probs": log_probs, "mean_nll": float(-log_probs.gather(-1, labels.unsqueeze(-1)).mean()),
            "support_ids": tuple(route.indices.cpu() for route in supports),
            "route_weights": tuple(route.weights.cpu() for route in supports)}


def compare(candidate, baseline):
    return {
        "all_log_probabilities": tensor_error(candidate["log_probs"], baseline["log_probs"]),
        "argmax_disagreement_fraction": float(
            (candidate["log_probs"].argmax(-1) != baseline["log_probs"].argmax(-1)).float().mean()),
        "changed_ordered_top_four_by_layer": [float((new != old).any(-1).float().mean())
                                              for new, old in zip(candidate["support_ids"], baseline["support_ids"], strict=True)],
        "changed_unordered_support_by_layer": [float((new.sort(-1).values != old.sort(-1).values).any(-1).float().mean())
                                                for new, old in zip(candidate["support_ids"], baseline["support_ids"], strict=True)],
        "route_weights_by_layer": [tensor_error(new, old) for new, old in
                                   zip(candidate["route_weights"], baseline["route_weights"], strict=True)],
        "mean_nll": candidate["mean_nll"],
        "mean_nll_delta": candidate["mean_nll"] - baseline["mean_nll"],
    }


def loss_and_gradients(legacy, device, net, x, y):
    with legacy._autocast(device, "bf16"):
        logits = net(x)
        loss = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten())
    variables = [(name, value) for name, value in net.named_parameters() if value.requires_grad]
    gradients = torch.autograd.grad(loss, [v for _, v in variables], allow_unused=True)
    return float(loss.detach()), {name: v.detach().cpu() for (name, _), v in zip(variables, gradients, strict=True)
                                 if v is not None}


def gradient_parity(candidate, baseline):
    loss, gradients = candidate
    old_loss, old_gradients = baseline
    assert gradients.keys() == old_gradients.keys() and gradients
    errors = {name: tensor_error(value, old_gradients[name]) for name, value in gradients.items()}
    return {"loss_exact": loss == old_loss, "loss_abs_delta": abs(loss - old_loss),
            "gradient_exact_tensor_count": sum(value["exact"] for value in errors.values()),
            "gradient_tensor_count": len(errors), "gradient_error_by_parameter": errors,
            "gradient_max_abs": max(v["max_abs"] for v in errors.values())}


@torch.inference_mode()
def explicitly_requested(legacy, device, net, x):
    with legacy._autocast(device, "bf16"):
        plain, recorded = net(x, return_diagnostics=True)
    return plain.cpu(), recorded


def requested_diagnostic_parity(candidate, baseline):
    logits, diagnostics = candidate
    old_logits, old_diagnostics = baseline
    assert torch.equal(logits, old_logits)
    assert len(diagnostics) == len(old_diagnostics) == 3
    delta = 0.0
    for new, old in zip(diagnostics, old_diagnostics, strict=True):
        assert new.keys() == old.keys()
        for name, value in new.items():
            # The stock GPU scatter reduction can change its addition order.
            assert isclose(value, old[name], rel_tol=2e-6, abs_tol=2e-7)
            delta = max(delta, abs(value - old[name]))
    return {"logits_exact": True, "diagnostics_exact": delta == 0, "diagnostics_max_abs": delta}


def timed(legacy, device, net, optimizer, pairs):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    measured = []
    for block in range(BLOCKS):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        t0 = perf_counter()
        start.record()
        for x, y in pairs[block * BLOCK_STEPS:(block + 1) * BLOCK_STEPS]:
            pilot.one_step(legacy, device, net, optimizer, x, y)
        end.record()
        end.synchronize()
        elapsed = perf_counter() - t0
        measured.append({"wall_ms_per_update": elapsed * 1000 / BLOCK_STEPS,
                         "cuda_event_ms_per_update": start.elapsed_time(end) / BLOCK_STEPS,
                         "wall_labels_per_second": pilot.BATCH * pilot.WIDTH * BLOCK_STEPS / elapsed})
    return {"blocks": measured,
            "median_wall_labels_per_second": median(v["wall_labels_per_second"] for v in measured),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def with_span(name, fn):
    def scoped(*args, **kwargs):
        with record_function("TinyStories:" + name):
            return fn(*args, **kwargs)
    return scoped


@contextmanager
def instrument(net):
    from kam.memory import sparse_kam

    stats = sparse_kam.routing_diagnostics
    originals = [(module, module.forward, name) for layer in net.memory_layers
                 for module, name in ((layer.router, "router"), (layer.experts, "expert"))]
    try:
        sparse_kam.routing_diagnostics = with_span("route-statistics", stats)
        for module, before, name in originals:
            module.forward = with_span(name, before)
        yield
    finally:
        sparse_kam.routing_diagnostics = stats
        for module, before, _ in originals:
            module.forward = before


def nearest_span(event):
    while event is not None:
        if event.name.startswith("TinyStories:"):
            return event.name.split(":", 1)[1]
        event = event.cpu_parent
    return "unscoped"


def trace_summary(events, requested_only):
    device_us, device_count, span_cpu_us, span_count = Counter(), Counter(), Counter(), Counter()
    linked_us, linked_calls, cpu_operation_count = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for event in events:
        if event.device_type == DeviceType.CUDA:
            device_us[event.name] += event.device_time_total / TRACE_STEPS
            device_count[event.name] += 1 / TRACE_STEPS
        elif event.device_type == DeviceType.CPU and not event.is_async:
            scope = nearest_span(event)
            if event.name.startswith("TinyStories:"):
                span_cpu_us[scope] += event.cpu_time_total / TRACE_STEPS
                span_count[scope] += 1 / TRACE_STEPS
            elif event.name.startswith("aten::") or event.name.startswith("cuda"):
                cpu_operation_count[scope][event.name] += 1 / TRACE_STEPS
            for kernel in event.kernels:
                linked_us[scope][kernel.name] += kernel.duration / TRACE_STEPS
                linked_calls[scope][kernel.name] += 1 / TRACE_STEPS
    expected = set(SPANS) - ({"route-statistics"} if requested_only else set())
    assert set(span_count) == expected
    return {
        "status": "device_activity" if device_count else "no_cuda_device_events",
        "device_us_per_update_sum": sum(device_us.values()),
        "device_event_count_per_update": sum(device_count.values()),
        "device_us_by_event": device_us,
        "device_event_count_by_name": device_count,
        "span_host_us_per_update": span_cpu_us,
        "span_count_per_update": span_count,
        "scoped_device_us_per_update": {scope: sum(t.values()) for scope, t in linked_us.items()},
        "scoped_device_us_by_event": linked_us,
        "scoped_device_event_count_by_name": linked_calls,
        "scoped_cpu_operation_count_by_name": cpu_operation_count,
        "interpretation": "CPU scopes include host waits; summed device durations can overlap and need not equal wall time",
    }


def trace(legacy, device, net, opt, pairs, requested_only):
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
        torch.cuda.synchronize()
    with instrument(net), profile(activities=activities) as prof:
        for x, y in pairs:
            opt.zero_grad(set_to_none=True)
            with legacy._autocast(device, "bf16"):
                logits = net(x)
                loss = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten())
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite trace-only training batch")
            with record_function("TinyStories:loss-backward"):
                loss.backward()
            with record_function("TinyStories:optimizer"):
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
    return trace_summary(prof.events(), requested_only)


def run(work, history, corpus, gpu):
    torch.set_num_threads(1)
    lock, trial = lock_for(work, history)
    lockpath = work / "manifest.json"
    assert json.loads(lockpath.read_bytes()) == lock
    legacy = pilot.import_history(history)
    device = torch.device("cuda" if gpu else "cpu")
    if gpu:
        assert torch.cuda.get_device_name() == "NVIDIA L4" and torch.cuda.is_bf16_supported()
    train = pilot.open_corpus(corpus, "train")
    windows = pilot.get_windows(train, trial["ordered_starts"])
    windows_sha = sha256(windows.tobytes()).hexdigest()
    assert windows_sha == lock["pilot_raw_training_windows_sha256"]
    chosen = windows if gpu else windows[:, :2]
    x = torch.from_numpy(chosen[:, :, :-1].copy()).long().to(device)
    y = torch.from_numpy(chosen[:, :, 1:].copy()).long().to(device)
    pairs = list(zip(x, y, strict=True))
    probe = pairs[-1]
    out = {}
    reference_initial = reference_late = None
    reference_gradients = reference_replay = reference_explicit = None
    for name, settings in ARMS.items():
        if gpu:
            torch.cuda.empty_cache()
        net, opt = pilot.make(legacy, "T-KAM-F", SEED, device)
        keys = pilot.key_hashes(net)
        configure(net, *settings)
        initial = fingerprint(legacy, device, net, *probe)
        if name == REFERENCE:
            parity_probe = tuple(v[:2] for v in probe)
            reference_gradients = loss_and_gradients(legacy, device, net, *parity_probe)
            reference_replay = gradient_parity(loss_and_gradients(legacy, device, net, *parity_probe), reference_gradients)
            reference_explicit = explicitly_requested(legacy, device, net, parity_probe[0])
        parity = None
        if name == LAZY:
            parity = gradient_parity(loss_and_gradients(legacy, device, net, *parity_probe), reference_gradients)
            assert parity["loss_exact"]
            parity["explicit_diagnostics"] = requested_diagnostic_parity(
                explicitly_requested(legacy, device, net, parity_probe[0]), reference_explicit)
            if not gpu:
                assert parity["gradient_max_abs"] == reference_replay["gradient_max_abs"] == 0
                assert parity["explicit_diagnostics"]["diagnostics_exact"]
            parity["stock_repeat"] = reference_replay
        for a, b in pairs[:WARM if gpu else 4]:
            pilot.one_step(legacy, device, net, opt, a, b)
        timing = timed(legacy, device, net, opt, pairs[WARM:FIT_STEPS]) if gpu else None
        late = fingerprint(legacy, device, net, *probe)
        assert key_hashes_unchanged(net, keys)
        if name == REFERENCE:
            reference_initial, reference_late = initial, late
        early = compare(initial, reference_initial)
        assert early["all_log_probabilities"]["exact"] and not any(early["changed_ordered_top_four_by_layer"])
        assert all(v["exact"] for v in early["route_weights_by_layer"])
        traced = trace(legacy, device, net, opt, pairs[FIT_STEPS:FIT_STEPS + TRACE_STEPS], name == LAZY)
        out[name] = {"settings": lock["arm_settings"][name], "timing": timing, "same_weights": early,
                     "after_training": compare(late, reference_late), "same_weights_gradient_parity": parity,
                     "trace": traced}
        if timing:
            print(name, timing["median_wall_labels_per_second"], flush=True)
        del net, opt
    result = {"protocol": PROTOCOL, "manifest_sha256": pilot.digest(lockpath), "torch": str(torch.__version__),
              "mode": device.type, "gpu": torch.cuda.get_device_name() if gpu else None,
              "training_windows_sha256": windows_sha, "updates_before_final_fidelity": FIT_STEPS if gpu else 4,
              "quality_probe_label_count": probe[1].numel(), "local_route_and_adjoint_fixture": fixture(), "arms": out}
    pilot.save(work / f"bottlenecks-{device.type}.json", result)


def key_hashes_unchanged(net, original):
    return len(original) == 3 and pilot.key_hashes(net) == original


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "cpu", "l4"))
    parser.add_argument("work", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("corpus", type=Path)
    args = parser.parse_args()
    if args.phase == "freeze":
        lock, _ = lock_for(args.work, args.history)
        pilot.save(args.work / "manifest.json", lock)
    else:
        run(args.work, args.history, args.corpus, args.phase == "l4")
