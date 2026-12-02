"""Generated-only static Inductor timing for the E229 key shape transform."""

from argparse import ArgumentParser
from gc import collect
from pathlib import Path
from statistics import median
from time import monotonic

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import context_qk
from fit_common import locks, make_model, runtime
from run_generated_timing import canary, cuda_peak, import_history, move, param_pin, raw_equal, step
from source_qualify import digest, require, write


SEED = 240173
STEPS = 32
WARM = 8
BLOCKS = 5


def check_clock(start):
    require(monotonic() - start < 240, "application exceeded 240 seconds")


def shift_zero(rows):
    modified = rows.clone(memory_format=torch.preserve_format)
    modified[0, 0, 0, :] = 0
    modified[0, 0, 1, ::2] = -0.0
    modified[0, 0, 1, 1::2] = 0.0
    return modified


def tensor_pairs(reference, candidate, net, generated, cfg, start):
    rng = torch.Generator(device="cuda").manual_seed(SEED + 1)
    x = move(generated[0])[0]
    carriers_seen = []

    def capture(module, args):
        carriers_seen.append(module.projections(args[0])[1].detach())

    handle = net.blocks[0].attn.register_forward_pre_hook(capture)
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            net(x)
    finally:
        handle.remove()
    require(len(carriers_seen) == 1, "generated key capture must observe exactly one target layer")
    template = carriers_seen[0]
    first_compile_s = None
    reports = []
    for i, scale in enumerate((1., 2.**-16, 2.**7, 1., 1., 2.**-16, 1., 2.**7)):
        check_clock(start)
        carriers = [template, torch.randn(template.shape, device="cuda", generator=rng).to(torch.bfloat16)]
        raw = torch.empty_strided(template.shape, template.stride(), dtype=template.dtype, device="cuda")
        raw.copy_(carriers[i % 2] * scale)
        if i in (2, 5, 7):
            raw.copy_(shift_zero(raw))
        upstream = torch.randn(raw.shape, device="cuda", generator=rng).to(torch.bfloat16)
        data = []
        for mode, fn in (("eager", reference), ("compiled", candidate)):
            t = raw.detach().requires_grad_(True)
            torch.cuda.synchronize()
            begin = monotonic()
            y = fn(t)
            g, = torch.autograd.grad(y, (t,), upstream)
            torch.cuda.synchronize()
            if i == 0 and mode == "compiled":
                first_compile_s = monotonic() - begin
            require(torch.isfinite(y).all() and torch.isfinite(g).all(), "generated shape/gradient not finite")
            data.append((y.detach(), g.detach()))
        (y0, g0), (y1, g1) = data
        fields = {}
        for name, a, b in (("forward", y0, y1), ("gradient", g0, g1)):
            raw_distance = (a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16))
            delta = (a.float() - b.float()).abs()
            fields[name] = {
                "exact_bits": raw_equal(a, b),
                "nonexact_bf16_words": int(raw_distance.sum()),
                "elements": a.numel(),
                "maximum_absolute_error": float(delta.max()),
            }
        reports.append(fields)
    return {"first_shape_forward_backward_seconds": first_compile_s, "pairs": reports,
            "projected_size": list(template.shape), "projected_stride": list(template.stride())}


def paired_interval(name, state, transform, calls):
    net, opt = state
    context_qk.norm_preserving_silu = transform
    torch.cuda.synchronize()
    first = torch.cuda.Event(enable_timing=True)
    last = torch.cuda.Event(enable_timing=True)
    start = monotonic()
    first.record()
    values = [step(net, opt, x, y) for x, y in calls]
    last.record()
    torch.cuda.synchronize()
    wall = monotonic() - start
    elapsed = first.elapsed_time(last) / 1000.
    require(wall > 0 and 0 < elapsed <= wall + .002 and torch.isfinite(torch.stack(values)).all(),
            "generated timed interval invalid")
    n = len(calls) * calls[0][1].numel()
    return {"arm": name, "host_s": wall, "cuda_s": elapsed, "fits": len(calls),
            "labels": n, "labels_per_host_s": n / wall}


def main(a):
    start = monotonic()
    _, cfg = locks(a.fit_lock)
    env = runtime(cfg)
    legacy = import_history(a.history, a.ld02, cfg)
    ref = context_qk.norm_preserving_silu
    compiled = torch.compile(ref, backend="inductor", fullgraph=True, dynamic=False)
    rng = np.random.default_rng(SEED)
    total = WARM + STEPS * BLOCKS
    raw = rng.integers(0, 256, (total, cfg["batch"], cfg["story_window_bytes"]), dtype=np.uint8)
    torch.cuda.reset_peak_memory_stats()
    lanes = {}
    tensors = None
    canaries = {}
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        try:
            common = None
            for name, transform in (("eager", ref), ("compiled", compiled)):
                check_clock(start)
                model, opt, init = make_model(legacy, cfg, "key", SEED)
                if common is None:
                    common = init
                require(init == common, "generated initial weights changed")
                if tensors is None:
                    tensors = tensor_pairs(ref, compiled, model, raw, cfg, start)
                context_qk.norm_preserving_silu = transform
                before = monotonic()
                canaries[name] = canary(model, move(raw[0])[0], "key", cfg)
                canaries[name]["generated_first_model_canary_s"] = monotonic() - before
                lanes[name] = (model, opt)
            dataset = [move(row) for row in raw]
            warm_losses = {}
            warm_state = {}
            for name, fn in (("eager", ref), ("compiled", compiled)):
                net, opt = lanes[name]
                context_qk.norm_preserving_silu = fn
                check_clock(start)
                warm_losses[name] = torch.stack([step(net, opt, x, y) for x, y in dataset[:WARM]])
                torch.cuda.synchronize()
                require(torch.isfinite(warm_losses[name]).all(), "nonfinite optimizer trace")
                warm_state[name] = param_pin(net)
            blocks = []
            for i in range(BLOCKS):
                check_clock(start)
                first = WARM + i * STEPS
                rows = dataset[first:first + STEPS]
                order = (("eager", ref), ("compiled", compiled))
                if i % 2:
                    order = order[::-1]
                blocks.append({name: paired_interval(name, lanes[name], fn, rows) for name, fn in order})
        finally:
            context_qk.norm_preserving_silu = ref
    require(len(blocks) == BLOCKS, "missing paired timing block")
    peak = cuda_peak()
    require(max(peak.values()) <= cfg["timing"]["peak_allocated_or_reserved_bytes"], "peak memory ceiling")
    exact_tensors = all(f["exact_bits"] for row in tensors["pairs"] for f in row.values())
    exact_losses = raw_equal(warm_losses["eager"], warm_losses["compiled"])
    exact_params = warm_state["eager"] == warm_state["compiled"]
    savings = [(b["eager"]["host_s"] - b["compiled"]["host_s"]) / b["eager"]["host_s"] for b in blocks]
    eager = median(b["eager"]["host_s"] for b in blocks)
    speed = median(b["compiled"]["host_s"] for b in blocks)
    check_clock(start)
    result = {
        "study": "kam-e240-generated-inductor-key-shape",
        "generated_only": True,
        "checkpoint_or_native_source_opened": False,
        "protocol_sha256": digest(Path(__file__).with_name("PROTOCOL.md")),
        "runtime": env,
        "tensor_fidelity": tensors,
        "generated_canaries": canaries,
        "warm_steps": WARM,
        "warm_loss_bits_exact": exact_losses,
        "warm_final_weights_bitwise_exact": exact_params,
        "paired_blocks": blocks,
        "paired_median_host_saving": median(savings),
        "median_eager_to_compiled_speed_ratio": eager / speed,
        "favorable_blocks": sum(v > 0 for v in savings),
        "precompile_overhead_amortized_per_update_s": tensors["first_shape_forward_backward_seconds"] / 4883,
        "only_warm_path_plus_initial_compile_estimated_total_at_4883_steps": {
            "eager": 4883 * eager / STEPS,
            "compiled": 4883 * speed / STEPS + tensors["first_shape_forward_backward_seconds"],
        },
        "peak": peak,
        "elapsed_s": monotonic() - start,
        "exact_speed_candidate_admitted": exact_tensors and exact_losses and exact_params
                                           and median(savings) >= .05 and sum(v > 0 for v in savings) >= 4,
    }
    print(write(a.output, result))
    del lanes
    collect()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--fit-lock", required=True)
    for name in ("history", "ld02", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    main(p.parse_args())
