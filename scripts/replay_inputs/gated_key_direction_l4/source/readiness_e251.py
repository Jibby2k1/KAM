"""E251 generated-only source-backed BF16 checks and phase-separated timing."""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from time import monotonic, monotonic_ns

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from context_qk import install
from gated_key import GatedCausalKey, POLICIES, condition_key
from run_generated_timing import cuda_peak, import_history, raw_equal
from source_qualify import HERE, checked, digest, require, write


def controls():
    path = HERE / "GPU_LOCK_E251.json"
    lock = json.loads(path.read_bytes())
    pins = {
        "E251_CPU_STAGE.sha256": lock["cpu_stage_manifest_sha256"],
        "SOURCE_TIMING_LOCK.json": lock["e229_timing_lock_sha256"],
        "context_qk.py": lock["e229_context_qk_sha256"],
        "run_generated_timing.py": lock["e229_generated_helper_sha256"],
        "source_qualify.py": lock["e229_auth_helper_sha256"],
    }
    require(all(digest(HERE / name) == pin for name, pin in pins.items()), "pinned E229 or E251 source changed")
    cfg = checked(HERE / "SOURCE_TIMING_LOCK.json", lock["e229_timing_lock_sha256"])
    require(lock["modes"] == ["identity", *POLICIES] and cfg["batch"] == 16 and cfg["story_window_bytes"] == 129
            and cfg["model"] == [384, 8, 3, 2304, 256, 128, 10_000_128]
            and (lock["gpu"], lock["runtime"], lock["cuda"], lock["sdpa_backend"])
            == tuple(cfg["timing"][key] for key in ("gpu", "torch", "cuda", "force_sdpa_backend")),
            "E229 architecture, backend or runtime changed")
    return cfg, lock


def gate_params(net):
    return tuple(block.attn.key_scalar for block in net.blocks if isinstance(block.attn, GatedCausalKey))


def original_params(net):
    return {name: value for name, value in net.named_parameters() if not name.endswith(".key_scalar")}


def parameter_pin(net):
    h = sha256()
    for name, value in original_params(net).items():
        h.update(name.encode() + b"\0" + value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def build_models(legacy, cfg, lock, device):
    seed = cfg["timing"]["seed"]
    legacy._seed_everything(seed)
    base, _ = legacy.build_baseline("T-WIDE", scale="10M", vocab_size=256, max_seq_len=128,
                                    num_supports=1024, top_k=4, seed=seed, target_parameters=10_000_000)
    c = base.config
    original_count = sum(p.numel() for p in base.parameters() if p.requires_grad)
    require([c.d_model, c.n_heads, c.n_layers, c.d_ff, c.vocab_size, c.max_seq_len, original_count] == cfg["model"]
            and not base.memory_layers, "historical bank-free model shell changed")
    nets = {"identity": install(deepcopy(base), "identity")}
    for mode in POLICIES:
        net = deepcopy(base)
        for block in net.blocks:
            block.attn = GatedCausalKey(block.attn, mode)
        nets[mode] = net
    budget = {mode: sum(p.numel() for p in net.parameters()) for mode, net in nets.items()}
    require(budget == {"identity": original_count, **{m: original_count + c.n_layers for m in POLICIES}}
            and all(len(gate_params(nets[m])) == c.n_layers for m in POLICIES), "unmatched extra trainable scalars")
    for mode in POLICIES:
        require(all(p.shape == torch.Size([]) and p.dtype == torch.float32 and p.requires_grad and p.item() == 0
                    for p in gate_params(nets[mode])), "wrong zero scalar identity initialization")
    pins = {parameter_pin(net) for net in nets.values()}
    require(len(pins) == 1, "original FP32 parameter values were mismatched")
    return {mode: net.to(device).train() for mode, net in nets.items()}, budget, pins.pop()


def autocast_logits(net, x):
    with torch.autocast(x.device.type, dtype=torch.bfloat16):
        logits = net(x)
    require(logits.dtype == torch.bfloat16 and logits.shape == (*x.shape, 256) and torch.isfinite(logits).all(),
            "registered BF16 full-model output missing")
    return logits


def loss_backward(net, x, y):
    with torch.autocast(x.device.type, dtype=torch.bfloat16):
        logits = net(x)
        loss = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten())
    loss.backward()
    return logits.detach(), loss.detach()


def scalar_gradients(net, lock):
    gradients = [p.grad for p in gate_params(net)]
    require(len(gradients) == 3
            and all(g is not None and bool(torch.isfinite(g)) and abs(float(g)) > lock["gradient"]["min_abs_scalar"]
                    for g in gradients), "a scalar gradient was missing, nonfinite, or negligible")
    return [abs(float(g)) for g in gradients]


def detached_gradients(net):
    out = {}
    for name, value in original_params(net).items():
        require(value.grad is not None and bool(torch.isfinite(value.grad).all()), "original gradient was missing or nonfinite")
        out[name] = value.grad.detach()
    return out


def compare_gradients(base, other, lock):
    gate = lock["gradient"]
    require(base.keys() == other.keys(), "original gradient scope changed")
    worst_point, worst_l2, max_abs = 0., 0., 0.
    for name, ref in base.items():
        test = other[name]
        require(test.shape == ref.shape and test.dtype == ref.dtype == torch.float32, "original gradient geometry changed")
        err = (ref - test).abs()
        denom = gate["pointwise_atol"] + gate["pointwise_rtol"] * ref.abs()
        worst_point = max(worst_point, float((err / denom).max()))
        worst_l2 = max(worst_l2, float(err.norm()) / max(float(ref.norm()), gate["min_reference_norm"]))
        max_abs = max(max_abs, float(err.max()))
    passed = worst_point <= 1 and worst_l2 <= gate["max_per_tensor_relative_l2"]
    return {"parameter_gradient_tensors": len(base), "max_pointwise_tolerance_fraction": worst_point,
            "max_per_tensor_relative_l2": worst_l2, "max_absolute_difference": max_abs, "passed": passed}


@torch.inference_mode()
def signed_zeros(device, lock):
    values = [-0., 0., -0., 0., 0., -0., 0., -0., -2., 0., 3., -0., -1., .5, .25, 2.]
    x = torch.tensor(values, device=device, dtype=torch.bfloat16).reshape(1, 1, 2, 8)
    zero = x == 0
    require(bool(torch.signbit(x[zero]).any()) and bool((~torch.signbit(x[zero])).any()), "signed-zero positive control missing")
    zeros = {}
    for mode in POLICIES:
        a = condition_key(x, x.new_zeros((), dtype=torch.float32), mode)
        b = condition_key(x, x.new_tensor(lock["nonzero_scalar_presets"][0], dtype=torch.float32), mode)
        zeros[mode] = raw_equal(x, a) and raw_equal(x[zero], b[zero]) and not raw_equal(x[:, :, 1:, :], b[:, :, 1:, :])
    require(all(zeros.values()), "zero sign or nonzero-key positive control failed")
    return zeros


def geometry_report(raw, changed, scalar, mode, lock):
    t = lock["geometry"]
    x, y = raw.float(), changed.float()
    norm, moved = torch.linalg.vector_norm(x, dim=-1), torch.linalg.vector_norm(y, dim=-1)
    active = (norm > t["near_zero_input_norm"]) & (moved > t["near_zero_input_norm"])
    require(bool(active.any()) and bool(torch.isfinite(y).all()), "active finite projected keys missing")
    require(bool(((norm <= t["near_zero_input_norm"]) == (moved <= t["near_zero_input_norm"])).all()),
            "nonzero gate changed the zero-key population")
    orig, other = x[active], y[active]
    n, m = norm[active], moved[active]
    coefficient = (orig * other).sum(-1) / n.square()
    orthogonal = torch.linalg.vector_norm(other - coefficient.unsqueeze(-1) * orig, dim=-1) / m
    target = 1. if mode == "direction" else float(torch.exp(torch.tanh(scalar.float())))
    max_ratio_error = float(((m / n) / target - 1).abs().max())
    max_residual = float(orthogonal.max())
    median_residual = float(orthogonal.median())
    require(max_ratio_error <= t["max_bf16_relative_norm_or_scale_error"], "registered BF16 norm or scale target missed")
    if mode == "direction":
        require(median_residual >= t["min_direction_median_orthogonal_fraction"],
                "directional gate did not move the median key off its original axis")
    else:
        require(max_residual <= t["max_temperature_orthogonal_fraction"] and abs(target - 1.) > .1,
                "temperature failed its radial control")
    return {"head_key_rows": norm.numel(), "active_head_key_rows": int(active.sum()),
            "max_bf16_relative_norm_or_scale_error": max_ratio_error,
            "median_orthogonal_fraction": median_residual, "max_orthogonal_fraction": max_residual,
            "target_norm_multiplier": target}


@torch.inference_mode()
def projections(net, x, mode, lock, nonzero=False):
    evidence, handles, values = [], [], []

    def inspect(module, args):
        before = module.projections(args[0])
        after = module.conditioned(*before)
        require(all(value.dtype == torch.bfloat16 and bool(torch.isfinite(value).all())
                    for value in (*before, *after)), "nonfinite or non-BF16 QKV projection")
        require(raw_equal(before[0], after[0]) and raw_equal(before[2], after[2]), "Q or V changed")
        if not nonzero:
            require(raw_equal(before[1], after[1]), "zero gate changed K bits")
            values.append(tuple(a.detach() for a in before))
        elif mode != "identity":
            evidence.append(geometry_report(before[1], after[1], module.key_scalar, mode, lock))

    try:
        handles.extend(block.attn.register_forward_pre_hook(inspect) for block in net.blocks)
        logits = autocast_logits(net, x)
    finally:
        for handle in handles:
            handle.remove()
    return logits, tuple(values), evidence


@torch.inference_mode()
def causal(net, x):
    cut = x.shape[1] // 2
    close = x.clone()
    close[:, cut:] = (close[:, cut:] + 97) % 256
    early = x.clone()
    early[:, 0] = (early[:, 0] + 113) % 256
    y = autocast_logits(net, x)
    later = autocast_logits(net, close)
    before = autocast_logits(net, early)
    require(raw_equal(y[:, :cut], later[:, :cut]) and not raw_equal(y[:, cut:], later[:, cut:])
            and not raw_equal(y[:, :cut], before[:, :cut]), "causal future or two positive controls failed")
    return True


def qualify(nets, x, y, lock):
    zeros = signed_zeros(x.device, lock)
    ref_logits, ref_qkv, _ = projections(nets["identity"], x, "identity", lock)
    require(len(ref_qkv) == 3 and causal(nets["identity"], x), "stock projection or causal coverage incomplete")
    ref_train, ref_loss = loss_backward(nets["identity"], x, y)
    require(raw_equal(ref_logits, ref_train) and torch.isfinite(ref_loss), "identity backward path changed logits")
    ref_grad = detached_gradients(nets["identity"])
    evidence = {}
    for mode in POLICIES:
        net = nets[mode]
        out, qkv, _ = projections(net, x, mode, lock)
        require(raw_equal(out, ref_logits) and len(qkv) == 3
                and all(raw_equal(a, b) for ref, actual in zip(ref_qkv, qkv, strict=True)
                        for a, b in zip(ref, actual, strict=True)), "zero gates changed stock BF16 logits or QKV")
        require(causal(net, x), "zero gate causal check failed")
        train, objective = loss_backward(net, x, y)
        require(raw_equal(ref_train, train) and raw_equal(ref_loss.reshape(1), objective.reshape(1)), "zero gate changed training logits or loss")
        diff = compare_gradients(ref_grad, detached_gradients(net), lock)
        require(diff["passed"], f"zero-gate original gradient tolerance missed in {mode}: {diff}")
        at_zero = scalar_gradients(net, lock)
        net.zero_grad(set_to_none=True)
        with torch.no_grad():
            for param, val in zip(gate_params(net), lock["nonzero_scalar_presets"], strict=True):
                param.fill_(val)
        treated, _, geometry = projections(net, x, mode, lock, nonzero=True)
        require(len(geometry) == 3 and not raw_equal(treated, ref_logits)
                and causal(net, x), "nonzero geometry, logit change or causal guard failed")
        _, nonzero_loss = loss_backward(net, x, y)
        require(bool(torch.isfinite(nonzero_loss)), "nonzero synthetic loss was not finite")
        nonzero_gradient = scalar_gradients(net, lock)
        require(detached_gradients(net), "nonzero gate missing original gradients")
        net.zero_grad(set_to_none=True)
        evidence[mode] = {"zero_stock_bf16_logits_loss_qkv_exact": True, "q_and_v_untreated_bitwise": True,
                          "zero_signed_bit_controls_passed": zeros[mode], "zero_and_nonzero_causal_controls_passed": True,
                          "zero_original_gradients": diff, "zero_scalar_gradient_abs_by_layer": at_zero,
                          "nonzero_scalar_gradient_abs_by_layer": nonzero_gradient,
                          "trained_like_nonzero_geometry_by_layer": geometry, "nonzero_logits_change_positive_control": True}
    nets["identity"].zero_grad(set_to_none=True)
    return evidence


def timing_guard(started, lock):
    require(monotonic() - started <= lock["timing"]["application_seconds"], "generated application clock exceeded")


def optimizer(net, legacy):
    weights, other = legacy._optimization_groups(net, "joint_sgd")
    require(not other and {id(p) for p in weights} == {id(p) for p in net.parameters()},
            "AdamW participation changed from E229")
    return torch.optim.AdamW(weights, lr=3e-4, weight_decay=.1)


def adam(net, opt):
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
    opt.step()


def clocks(net, opt, inputs, started, lock):
    timing_guard(started, lock)
    events = [tuple(torch.cuda.Event(enable_timing=True) for _ in range(3)) for _ in inputs]
    torch.cuda.synchronize()
    start = monotonic_ns()
    loss = []
    for (x, y), (before, between, after) in zip(inputs, events, strict=True):
        opt.zero_grad(set_to_none=True)
        before.record()
        _, l = loss_backward(net, x, y)
        between.record()
        adam(net, opt)
        after.record()
        loss.append(l)
    torch.cuda.synchronize()
    wall = (monotonic_ns() - start) / 1.e9
    require(torch.isfinite(torch.stack(loss)).all(), "timed generated objective was not finite")
    fb = [a.elapsed_time(b) for a, b, _ in events]
    adamw = [b.elapsed_time(c) for _, b, c in events]
    require(wall > 0 and all(isfinite(v) and v > 0 for v in fb + adamw), "nonpositive or nonfinite phase timing")
    return {"updates": len(inputs), "wall_seconds": wall,
            "forward_backward_event_ms_per_update": sum(fb) / len(inputs),
            "clip_and_optimizer_event_ms_per_update": sum(adamw) / len(inputs)}


def trial(nets, legacy, raw, cfg, lock, started):
    t = lock["timing"]
    n_warm, n_block = t["warmup_updates"], t["updates_per_block"]
    input_tensor = torch.from_numpy(raw.astype(np.int64)).to("cuda")
    x, y = input_tensor[:, :, :-1].contiguous(), input_tensor[:, :, 1:].contiguous()
    inputs = tuple(zip(x, y, strict=True))
    opts = {mode: optimizer(net, legacy) for mode, net in nets.items()}
    modes = lock["modes"]
    for mode in modes:
        timing_guard(started, lock)
        state = [p.detach().clone() for p in gate_params(nets[mode])]
        losses = []
        for a, b in inputs[:n_warm]:
            opts[mode].zero_grad(set_to_none=True)
            _, loss = loss_backward(nets[mode], a, b)
            adam(nets[mode], opts[mode])
            losses.append(loss)
        torch.cuda.synchronize()
        require(torch.isfinite(torch.stack(losses)).all() and all(not raw_equal(p.reshape(1), q.reshape(1)) for p, q in zip(
            gate_params(nets[mode]), state, strict=True)), "generated AdamW warmup did not update every scalar")
    sample = {mode: [] for mode in modes}
    for i in range(t["rotated_blocks"]):
        for mode in modes[i % len(modes):] + modes[:i % len(modes)]:
            j = n_warm + i * n_block
            sample[mode].append(clocks(nets[mode], opts[mode], inputs[j:j + n_block], started, lock))
    fields = ("wall_ms_per_update", "forward_backward_event_ms_per_update", "clip_and_optimizer_event_ms_per_update")
    aggregates = {}
    for mode, rows in sample.items():
        aggregates[mode] = {field: np.quantile(
            [row["wall_seconds"] * 1000 / row["updates"] if field == fields[0] else row[field] for row in rows],
            (.5, .95)).tolist() for field in fields}
    overhead = {mode: {field: aggregates[mode][field][0] / aggregates["identity"][field][0] - 1
                       for field in fields} for mode in POLICIES}
    return {"rotated_blocks_by_mode": sample, "p50_p95_by_mode": aggregates,
            "median_fractional_overhead_vs_identity": overhead, "batch": cfg["batch"],
            "sequence_tokens": cfg["story_window_bytes"] - 1, "optimizer": "AdamW and unit gradient clipping",
            "inputs": "resident preloaded generated byte IDs and next-byte targets"}


def main(a):
    started = monotonic()
    cfg, lock = controls()
    cpu_path = HERE / "generated-full-model-cpu-fixture.json"
    cpu = json.loads(cpu_path.read_bytes())
    require(cpu["passed"] is True and cpu["generated_only"] is True
            and cpu["shape"] == [cfg["batch"], cfg["story_window_bytes"] - 1, cfg["model"][4]],
            "the generated full-shape CPU qualification is missing")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
            and torch.cuda.get_device_name() == lock["gpu"] and torch.__version__ == lock["runtime"]
            and torch.version.cuda == lock["cuda"], "unregistered GPU, runtime or BF16")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    legacy = import_history(a.history, a.ld02, cfg)
    torch.cuda.reset_peak_memory_stats()
    models, budget, pin = build_models(legacy, cfg, lock, "cuda")
    t = lock["timing"]
    steps = t["warmup_updates"] + t["rotated_blocks"] * t["updates_per_block"]
    raw = np.random.default_rng(lock["generated_seed"]).integers(
        0, 256, size=(steps + 1, cfg["batch"], cfg["story_window_bytes"]), dtype=np.uint8)
    probe = torch.from_numpy(raw[0].astype(np.int64)).to("cuda")
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        readiness = qualify(models, probe[:, :-1].contiguous(), probe[:, 1:].contiguous(), lock)
        timing = trial(models, legacy, raw[1:], cfg, lock, started)
    peak = cuda_peak()
    require(max(peak.values()) <= t["peak_allocator_bytes"], "generated allocator limit exceeded")
    timing_guard(started, lock)
    result = {"study": lock["study"], "gpu_lock_sha256": digest(HERE / "GPU_LOCK_E251.json"),
              "generated_only": True, "source_backed_history_commit": cfg["history_commit"],
              "native_corpus_or_checkpoint_opened": False,
              "runtime": {"gpu": lock["gpu"], "torch": lock["runtime"], "cuda": lock["cuda"], "backend": lock["sdpa_backend"]},
              "initial_original_fp32_parameter_sha256": pin, "generated_stream_sha256": sha256(raw.tobytes()).hexdigest(),
              "matched_parameter_budget": budget, "stock_reference": "E229 fixed causal identity",
              "full_shape_cpu_fixture_sha256": digest(cpu_path),
              "full_probe_labels": cfg["batch"] * (cfg["story_window_bytes"] - 1), "qualification": readiness,
              "resource": timing, "gpu_peak": peak, "application_seconds": monotonic() - started, "passed": True}
    print("E251 generated readiness", write(a.output / "aggregate.json", result))


if __name__ == "__main__":
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    for name in ("history", "ld02", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(mode=0o700)
    try:
        main(args)
    except (ValueError, TypeError, RuntimeError, AssertionError, OSError) as exc:
        write(args.output / "stop.json", {"study": "E251", "status": "generated-readiness-stop",
                                          "exception_class": type(exc).__name__, "exception": str(exc),
                                          "generated_only": True, "native_corpus_or_checkpoint_opened": False})
        raise
