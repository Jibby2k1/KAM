"""Generated exact-order qualification and matched K1 CUDA timing."""
from argparse import ArgumentParser
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from types import MethodType
import os

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from fixed_expert import BANK, FEATURES, MAX_FLAT, TOPK, experimental_gather, fixed_oracle, registered
import profile_kam_expert_backward as old

HERE = Path(__file__).resolve().parent
LOCK = HERE / "E258_LOCK.json"
MODES = ("stock", "stock_repeat", "fixed")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def lock():
    scope = json.loads(LOCK.read_bytes())
    prior = HERE / "inherited-expert-backward-manifest.json"
    raw = prior.read_bytes()
    require(sha256(raw).hexdigest() == scope["inherited_expert_manifest_sha256"], "inherited operator manifest differs")
    upstream = json.loads(raw)
    require(upstream["protocol"] == old.PROTOCOL
            and sha256((HERE / "inherited-train-launch-manifest.json").read_bytes()).hexdigest()
            == upstream["training_manifest_sha256"]
            and all(sha256((HERE / name).read_bytes()).hexdigest() == pin for name, pin in upstream["sources"].items()),
            "inherited K1 source or training protocol differs")
    require((BANK, FEATURES, TOPK, MAX_FLAT) == (old.BANK, old.D, scope["registered_top_k"], scope["largest_supported_flat_slots"])
            and BANK == scope["registered_bank"] and FEATURES == scope["registered_feature_width"]
            and list(old.WIDTHS) == scope["shape_widths"] and old.prior.STEP_BATCH == scope["shape_batch"],
            "K1 registered operator or shape changed")
    return scope


def bits(a, b):
    return (a.shape == b.shape and a.dtype == b.dtype
            and torch.equal(a.detach().contiguous().reshape(-1).view(torch.uint8),
                            b.detach().contiguous().reshape(-1).view(torch.uint8)))


def fold_panel(device, widths, batch):
    gen = torch.Generator().manual_seed(258057)
    for width in widths:
        tokens = batch * width
        for name in ("diverse", "hot", "repeated_hot", "single_support"):
            route = torch.randn(tokens, BANK, generator=gen).topk(TOPK).indices
            if name in ("hot", "repeated_hot"):
                route[:, 0] = 0
                route[:, 1:] = torch.randn(tokens, BANK - 1, generator=gen).topk(TOPK - 1).indices + 1
            if name == "repeated_hot":
                route[:, 1:3] = 0
            if name == "single_support":
                route.zero_()
            dy = torch.randn(tokens, TOPK, FEATURES, generator=gen)
            dy.reshape(-1, FEATURES)[:, 0] = -0.
            if name == "single_support":
                # Changing the accumulation order produces a different result.
                feature = dy.reshape(-1, FEATURES)[:, 1]
                dy.reshape(-1, FEATURES)[:, 1:4].zero_()
                feature[:3] = torch.tensor([2. ** 24, 1., -(2. ** 24)])
                dy.reshape(-1, FEATURES)[3:5, 2] = torch.tensor([2. ** -149, -(2. ** -149)])
                dy.reshape(-1, FEATURES)[5, 3] = 2. ** -149
            yield width, name, route.to(device), dy.to(device)


def direct_case(ids, values, dy, arm, cpu_oracle=False):
    def run():
        output = values[ids] if arm != "fixed" else experimental_gather(values, ids, cpu_oracle=cpu_oracle)
        gradient, = torch.autograd.grad(output, values, dy)
        return output.detach(), gradient.detach()
    return run


def composed_case(ids, values, dtype, arm, cpu_oracle=False):
    gen = torch.Generator().manual_seed(258091)
    count = ids.shape[0]
    weight = torch.randn(count, TOPK, generator=gen).softmax(-1).to(device=ids.device, dtype=dtype).requires_grad_()
    dy = torch.randn(count, FEATURES, generator=gen).to(device=ids.device, dtype=torch.float32)
    current = values[ids] if arm != "fixed" else experimental_gather(values, ids, cpu_oracle=cpu_oracle)
    output = (weight.unsqueeze(-1) * current).sum(1)
    grads = torch.autograd.grad(output, (values, weight), dy)
    return output.detach(), *(g.detach() for g in grads)


def isolated(device, scope, batch, widths):
    reports = {}
    for width, layout, ids, dy in fold_panel(device, widths, batch):
        values = (torch.arange(BANK * FEATURES, device=device, dtype=torch.float32).reshape(BANK, FEATURES) / 1024).requires_grad_()
        stock = direct_case(ids, values, dy, "stock")()
        oracle = fixed_oracle(dy, ids).to(device)
        require(bits(stock[1], oracle), f"stock did not match the stable FP32 reference at {width}/{layout}")
        for _ in range(scope["stock_repeats"] - 1):
            observed = direct_case(ids, values, dy, "stock_repeat")()
            require(all(bits(a, b) for a, b in zip(stock, observed, strict=True)),
                    f"repeated stock gather or gradient changed at {width}/{layout}")
        fixed = direct_case(ids, values, dy, "fixed", cpu_oracle=True)()
        require(all(bits(a, b) for a, b in zip(stock, fixed, strict=True)),
                f"fixed gather or gradient differed at {width}/{layout}")
        for dtype in (torch.float32, torch.bfloat16):
            expected = composed_case(ids, values, dtype, "stock")
            observed = composed_case(ids, values, dtype, "fixed", cpu_oracle=True)
            require(all(bits(a, b) for a, b in zip(expected, observed, strict=True)),
                    f"composed forward, value or route-weight gradient differed at {width}/{layout}/{dtype}")
        if layout == "single_support":
            reverse = fixed_oracle(dy.reshape(-1, FEATURES).flip(0).reshape_as(dy), ids)
            require(oracle[0, 1] == 0 and reverse[0, 1] == 1 and not bits(oracle.cpu(), reverse),
                    "nonassociative positive control missing")
            require(int(oracle[0, 3].reshape(1).view(torch.int32).item()) == 1
                    and not torch.signbit(oracle[0, 0]), "subnormal or zero-sign control missing")
        reports[f"{width}/{layout}"] = {
            "flat_slots": ids.numel(), "max_collisions": int(ids.flatten().bincount(minlength=BANK).max()),
            "stock_repeats_exact": scope["stock_repeats"],
            "stable_reference_f32_bits": True, "fp32_and_bf16_weighted_output_and_both_grads_exact": True,
            "fixed_gather_bits": True,
        }
    return reports


def data(seed, split, count, batch, width, device):
    require(batch % len(old.prior.TASKS) == 0, "unequal task cohorts")
    per = batch // len(old.prior.TASKS)
    rows = old.prior.generate(seed, split, count * per, width)
    xs = np.stack([x.reshape(count, per, width) for x, _ in rows], axis=1).reshape(count, batch, width)
    ys = np.stack([y.reshape(count, per) for _, y in rows], axis=1).reshape(count, batch)
    return tuple(zip(torch.tensor(xs, device=device, dtype=torch.long),
                     torch.tensor(ys, device=device, dtype=torch.long), strict=True))


class Lane:
    def __init__(self, seed, mode, precision, device):
        self.mode, self.precision, self.device = mode, precision, device
        self.net = old.make(seed, "advanced", device).train()
        if mode == "fixed":
            def forward(bank, query, route):
                require(registered(bank.values, route.indices), "candidate K1 call left the registered shape and dtype")
                values = experimental_gather(bank.values, route.indices, cpu_oracle=(device == "cpu"))
                return (route.weights.unsqueeze(-1) * values).sum(dim=1)
            for block in self.net.memory_layers:
                block.experts.forward = MethodType(forward, block.experts)
        require(all(m.experts.values.shape == (BANK, FEATURES) and m.experts.values.dtype == torch.float32
                    for m in self.net.memory_layers), "K1 optimizer master values are not FP32")
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=.001, weight_decay=.01,
                                     fused=True, capturable=True) if device == "cuda" else torch.optim.AdamW(
                                         self.net.parameters(), lr=.001, weight_decay=.01)
        self.routes = []
        self.handles = tuple(block.router.register_forward_hook(self.record) for block in self.net.memory_layers)

    def record(self, _module, _inputs, result):
        self.routes.append((result.indices.detach(), result.weights.detach()))

    def step(self, x, y):
        self.routes.clear()
        self.opt.zero_grad(set_to_none=True)
        ctx = torch.autocast(self.device, dtype=torch.bfloat16) if self.precision == "bf16_autocast" else nullcontext()
        with ctx:
            logits = self.net(x)
            wanted = torch.bfloat16 if self.precision == "bf16_autocast" else torch.float32
            require(logits.dtype == wanted, "generated training logit precision differs")
            loss = cross_entropy(logits[:, -1, :old.prior.OPTIONS], y)
        loss.backward()
        self.opt.step()
        return logits.detach(), loss.detach()

    def compile_graph(self, x, y):
        self.input, self.target = x.clone(), y.clone()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.outputs = self.step(self.input, self.target)
        torch.cuda.synchronize()

    def replay(self, x, y):
        self.input.copy_(x)
        self.target.copy_(y)
        self.graph.replay()
        return self.outputs

    def age(self, expected):
        step = torch.stack([state["step"] for state in self.opt.state.values()])
        require(step.numel() == len(list(self.net.parameters())) and bool((step == expected).all()),
                "optimizer update count differs from the registered step schedule")

    def close(self):
        for hook in self.handles:
            hook.remove()


def concat_bits(tensors):
    return torch.cat([t.detach().contiguous().reshape(-1).view(torch.uint8) for t in tensors])


def collect(lane, logits):
    params = tuple(lane.net.parameters())
    buffers = tuple(lane.net.buffers())
    grads = tuple(p.grad for p in params)
    require(all(g is not None and g.dtype == torch.float32 for g in grads), "original FP32 gradient scope changed")
    opt = tuple(lane.opt.state[p] for p in params)
    require(all(set(s) == {"step", "exp_avg", "exp_avg_sq"} for s in opt), "optimizer state was incomplete")
    require(len(lane.routes) == 2, "wrong K1 route coverage")
    finite = torch.stack([torch.isfinite(v).all() for v in (*logits, *params, *grads)]).all()
    require(bool(finite), "generated K1 output, parameter or gradient became nonfinite")
    return {"logits_and_loss": concat_bits(logits),
            "route_ids_including_order": concat_bits([ids for ids, _ in lane.routes]),
            "route_weights": concat_bits([weight for _, weight in lane.routes]),
            "model_parameters_and_buffers": concat_bits((*params, *buffers)),
            "original_gradients": concat_bits(grads),
            "adamw_step_first_and_second_moments": concat_bits(
                [s[k] for s in opt for k in ("step", "exp_avg", "exp_avg_sq")])}


def parity(lanes, outputs, where):
    before = collect(lanes["stock"], outputs["stock"])
    for mode in ("stock_repeat", "fixed"):
        other = collect(lanes[mode], outputs[mode])
        for field, value in before.items():
            require(bits(value, other[field]), f"{where}/{mode}/{field} bitwise mismatch")


def timed_block(run, inputs):
    before, after = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    torch.cuda.synchronize()
    start = perf_counter()
    before.record()
    for x, y in inputs:
        run(x, y)
    after.record()
    torch.cuda.synchronize()
    ms_w, ms_d = (perf_counter() - start) * 1000 / len(inputs), before.elapsed_time(after) / len(inputs)
    require(np.isfinite(ms_w) and np.isfinite(ms_d) and min(ms_w, ms_d) > 0, "bad synchronized clock")
    return {"wall_ms_per_update": ms_w, "cuda_event_ms_per_update": ms_d}


def timing_stats(sweep):
    fields = ("wall_ms_per_update", "cuda_event_ms_per_update")
    out = {}
    for field in fields:
        b, c = [[r[field] for r in sweep[mode]] for mode in ("stock", "fixed")]
        out[field] = {"stock_ms_p50_p95": np.quantile(b, (.5, .95)).tolist(),
                      "fixed_ms_p50_p95": np.quantile(c, (.5, .95)).tolist(),
                      "paired_median_fractional_savings": median(1 - y / x for x, y in zip(b, c, strict=True))}
    return out


def fit_cell(scope, seed, width, precision, device, batch, local=False, begin=None):
    l = {mode: Lane(seed, mode, precision, device) for mode in MODES}
    warm = scope["timing_warmup"]
    n_eager = 4 if local else scope["training_eager_updates"]
    n_graph = 0 if local else scope["training_graph_updates"]
    common = data(seed, 258101, n_eager + n_graph + warm, batch, width, device)
    try:
        def eager_step(i):
            x, y = common[i]
            outs = {mode: lane.step(x, y) for mode, lane in l.items()}
            parity(l, outs, f"{seed}/{width}/{precision}/eager/{i}")

        if not local:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for i in range(warm):
                    eager_step(i)
            torch.cuda.current_stream().wait_stream(stream)
        else:
            for i in range(warm):
                eager_step(i)
        for i in range(warm, n_eager + warm):
            eager_step(i)
        for lane in l.values():
            lane.age(n_eager + warm)
        require(all(bool(torch.count_nonzero(block.experts.values.grad)) for block in l["stock"].net.memory_layers),
                "the final generated eager update did not reach both expert-value gradients")
        if local:
            return {"eager_exact_updates": n_eager + warm}
        for lane in l.values():
            lane.compile_graph(*common[-1])
            lane.age(n_eager + warm)
        for i, (x, y) in enumerate(common[n_eager + warm:]):
            outs = {mode: lane.replay(x, y) for mode, lane in l.items()}
            parity(l, outs, f"{seed}/{width}/{precision}/graph/{i}")
        for lane in l.values():
            lane.age(n_eager + warm + n_graph)
        repetitions, updates = scope["timing_pairs"], scope["timing_updates_per_block"]
        schedule = data(seed, 258103, repetitions * updates, batch, width, device)
        timing = {mode: [] for mode in ("stock", "fixed")}
        for j in range(repetitions):
            require(perf_counter() - begin <= scope["limits"]["application_seconds"], "application resource clock missed")
            modes = ("stock", "fixed") if (j + seed) % 2 == 0 else ("fixed", "stock")
            section = schedule[j * updates:(j + 1) * updates]
            for mode in modes:
                timing[mode].append(timed_block(l[mode].replay, section))
            # The repeated-stock control advances the same optimizer trajectory
            # outside both timing windows, then all live states are compared.
            for x, y in section:
                l["stock_repeat"].replay(x, y)
            outs = {mode: lane.outputs for mode, lane in l.items()}
            parity(l, outs, f"{seed}/{width}/{precision}/timed-block/{j}")
            for lane in l.values():
                lane.age(n_eager + warm + n_graph + (j + 1) * updates)
        result = timing_stats(timing)
        real = result["wall_ms_per_update"]["paired_median_fractional_savings"]
        return {"eager_exact_updates": n_eager + warm, "graph_exact_updates_before_timing": n_graph,
                "exact_timed_block_endpoints": repetitions, "matched_timed_updates_per_arm": len(schedule),
                "timing_blocks": timing, "timing": result,
                "registered_wall_speed_gate_passed": real >= scope["minimum_median_savings"]}
    finally:
        for lane in l.values():
            lane.close()


def operator_probe(scope):
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile
    from fixed_expert_triton import run

    reports = {}
    targets = ("diverse", "hot", "repeated_hot", "single_support")
    for _, name, ids, dy in fold_panel("cuda", [scope["shape_widths"][0]], scope["shape_batch"]):
        require(name in targets, "unregistered isolated workload")
        value = torch.zeros(BANK, FEATURES, device="cuda", requires_grad=True)
        candidates = {mode: direct_case(ids, value, dy, mode) for mode in ("stock", "fixed")}
        _, ptx = run(torch, ids, dy, BANK, FEATURES, return_ptx=True)
        require("add.rn.f32" in ptx, "round-to-nearest PTX contract missing")
        for action in candidates.values():
            for _ in range(scope["timing_warmup"]):
                action()
        observed = {mode: [] for mode in candidates}
        for i in range(scope["timing_pairs"]):
            for mode in tuple(candidates) if i % 2 == 0 else tuple(reversed(candidates)):
                observed[mode].append(timed_block(lambda _x, _y: candidates[mode](),
                                                  [(None, None)] * scope["timing_updates_per_block"]))
        kernels = {}
        for mode, action in candidates.items():
            try:
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    action()
                    torch.cuda.synchronize()
                names = [e.name for e in prof.events() if e.device_type == DeviceType.CUDA]
                kernels[mode] = {"status": "device_activity" if names else "no_device_activity",
                                 "generic_indexed_backward_calls": sum("indexing_backward_kernel" in x for x in names),
                                 "fixed_serial_fold_calls": sum("_fold" in x for x in names)}
            except (RuntimeError, AssertionError):
                kernels[mode] = {"status": "profile-unavailable"}
        reports[name] = {"timing": timing_stats(observed), "kernel_attribution": kernels,
                         "fixed_ptx_sha256": sha256(ptx.encode()).hexdigest()}
    return reports


def main(a):
    scope = lock()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    begin = perf_counter()
    if a.local:
        isolated_result = isolated("cpu", scope, 4, [scope["shape_widths"][0]])
        by_precision = {p: fit_cell(scope, scope["seeds"][0], scope["shape_widths"][0], p, "cpu", 4, local=True)
                        for p in ("fp32", "bf16_autocast")}
        result = {"study": scope["study"], "generated_only": True, "cuda_executed": False, "cpu_oracle_only": True,
                  "isolated": isolated_result, "trajectories": by_precision, "passed": True}
    else:
        import triton
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
                and torch.cuda.get_device_name() == scope["gpu"] and torch.version.cuda == scope["cuda"]
                and torch.__version__ == scope["torch"], "registered GPU/runtime mismatch")
        torch.cuda.reset_peak_memory_stats()
        isolated_result = isolated("cuda", scope, scope["shape_batch"], scope["shape_widths"])
        cells = {}
        for seed in scope["seeds"]:
            for width in scope["shape_widths"]:
                for p in ("fp32", "bf16_autocast"):
                    cells[f"{seed}/{width}/{p}"] = fit_cell(scope, seed, width, p, "cuda", scope["shape_batch"], begin=begin)
                    torch.cuda.empty_cache()
                    require(torch.cuda.max_memory_reserved() <= scope["limits"]["peak_allocator_bytes"],
                            "peak GPU reservation missed")
        operators = operator_probe(scope)
        require(perf_counter() - begin <= scope["limits"]["application_seconds"]
                and torch.cuda.max_memory_reserved() <= scope["limits"]["peak_allocator_bytes"],
                "final resource cap missed")
        result = {
            "study": scope["study"], "generated_only": True, "cuda_executed": True,
            "exact_gates_passed": True, "isolated": isolated_result, "trajectories": cells,
            "operator_probe_width": scope["shape_widths"][0], "operator_probe": operators,
            "isolated_kernel_replacement_observed_all_layouts": all(
                v["kernel_attribution"]["stock"].get("generic_indexed_backward_calls", 0) > 0
                and v["kernel_attribution"]["fixed"].get("generic_indexed_backward_calls") == 0
                and v["kernel_attribution"]["fixed"].get("fixed_serial_fold_calls", 0) > 0
                for v in operators.values()),
            "all_registered_wall_speed_gates_passed": all(c["registered_wall_speed_gate_passed"] for c in cells.values()),
            "gpu": scope["gpu"], "torch": scope["torch"], "cuda": scope["cuda"], "triton": triton.__version__,
            "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "application_seconds": perf_counter() - begin,
        }
    old.prior.write_json(a.output / "aggregate.json", result)
    print("E258 generated", sha256((a.output / "aggregate.json").read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--local", action="store_true")
    a = p.parse_args()
    a.output.mkdir(mode=0o700)
    try:
        main(a)
    except (ValueError, AssertionError, RuntimeError, OSError, ImportError) as exc:
        old.prior.write_json(a.output / "stop.json", {"study": "E258", "passed": False, "generated_only": True,
                                                      "failure": type(exc).__name__, "reason": str(exc)[:500],
                                                      "timing_promoted": False})
        raise
