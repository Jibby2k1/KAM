"""E232 full-shape RMSNorm reconstruction, fixed-coordinate edits, and raw parity."""
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from importlib.metadata import version

from causal_e225 import ACTIVE, CENTERS, MODES, configure, mode_name, reduce, sha
from common import require, read
from geometry import raw_equal
from rms_source_pin import source_audit
from symmetric_edit import GRID, FixedPredecessorEdit, apply, plan_edits, rms


HERE = Path(__file__).resolve().parent
SITE = "final_norm_input"
ARMS = ("no_op", "pre_recomputed_projected", "pre_recomputed_rotated",
        "pre_frozen_gain_projected", "pre_frozen_gain_rotated", "post_projected", "post_rotated")


def setup():
    from causal_e225 import HERE as e225_dir
    from transformers.models.llama import modeling_llama

    lock = read(HERE / "LOCK_E232.json")
    require(lock["generated_only"] is True and version("transformers") == lock["rms_source"]["transformers_version"] and
            tuple(lock["arm_order"]) == ARMS and
            lock["primary_nats_per_word"] == .1 and lock["model"] == [0, "untouched", "pretrained"] and
            sha(e225_dir / "E225_STAGE.sha256") == lock["e225_stage_sha256"] and
            sha(e225_dir / "E225_LOCK.json") == lock["e225_lock_sha256"] and
            sha(e225_dir / "PROTOCOL_E225.md") == lock["e225_protocol_sha256"],
            "Generated E232 protocol, branch or signed ancestry changed")
    for line in (e225_dir / "E225_STAGE.sha256").read_text().splitlines():
        pin, name = line.split("  ", 1)
        require(not name.startswith(("/", ".")) and "/" not in name and sha(e225_dir / name) == pin,
                "E225 source closed-set manifest changed")
    audit = source_audit(Path(modeling_llama.__file__).resolve(), lock["rms_source"])
    return lock, audit, configure()


def exact(torch, a, b):
    return a.shape == b.shape and a.dtype == b.dtype == torch.bfloat16 and raw_equal(torch, a, b)


def gain(torch, x, eps):
    return torch.rsqrt(x.to(torch.float32).pow(2).mean(-1, keepdim=True) + eps)


def normalized(torch, x, gamma, gains):
    require(gains.dtype == torch.float32 and gains.shape == (*x.shape[:-1], 1) and
            x.dtype == gamma.dtype == torch.bfloat16 and gamma.shape == x.shape[-1:] and
            gains.device == x.device == gamma.device, "Unexpected sources for fixed-gamma normalization")
    return gamma * (x.to(torch.float32) * gains).to(x.dtype)


def pick(x, b):
    return x[b.target_rows, b.target_positions]


def scatter(torch, x, b, target):
    old = pick(x, b)
    require(target.dtype == old.dtype == torch.bfloat16 and target.shape == old.shape and
            target.device == old.device, "Nonmatching target-only edit")
    result = x.clone()
    result[b.target_rows, b.target_positions] = target
    keep = torch.ones_like(b.valid)
    keep[b.target_rows, b.target_positions] = False
    require(exact(torch, result[keep], x[keep]) and exact(torch, pick(result, b), target),
            "Scatter changed a nontarget or missed a selected predecessor")
    return result


@dataclass
class Trace:
    inputs: object = None
    old_gain: object = None
    stock: object = None
    used: object = None
    head_called: bool = False


def forward(dec, b, mode, patch_out=None, pre_values=None, pre_expected=None, expected_inputs=None):
    """The sole altered forward still calls the untouched Decoder.logits target head."""
    torch = dec.torch
    norm = dec.model.model.norm
    head = dec.model.lm_head
    row, pos = b.target_rows, b.target_positions
    require(row.shape == pos.shape == b.gold.shape and row.ndim == 1 and row.numel() and
            bool(((row >= 0) & (row < b.ids.shape[0]) & (pos >= 0) & (pos < b.ids.shape[1])).all()) and
            (row * b.ids.shape[1] + pos).unique().numel() == row.numel() and bool(b.valid[row, pos].all()),
            "Unexpected target predecessor coordinates")
    trace = Trace()

    def before_norm(_module, args, kwargs):
        require(trace.inputs is None, "Original RMSNorm saw multiple inputs")
        h = args[0] if args else kwargs["hidden_states"]
        require(h.shape[:2] == b.ids.shape and h.ndim == 3 and h.dtype == torch.bfloat16 and
                bool(torch.isfinite(h).all()), "Unexpected original full physical RMSNorm input")
        if expected_inputs is not None:
            require(exact(torch, h, expected_inputs), "Same carrier no longer has its original full norm input")
        trace.inputs = h.detach()

    def after_norm(_module, _args, output):
        require(trace.stock is None and trace.inputs is not None and type(output) is torch.Tensor,
                "Cannot verify stock RMSNorm output")
        x = trace.inputs
        trace.old_gain = gain(torch, x, norm.variance_epsilon)
        require(bool(torch.isfinite(trace.old_gain).all() & (trace.old_gain > 0).all() & torch.isfinite(output).all()),
                "Nonfinite or nonpositive RMSNorm old/new gain")
        reference = normalized(torch, x, norm.weight, trace.old_gain)
        require(exact(torch, reference, output) and exact(torch, pick(reference, b), pick(output, b)),
                "Whole-tensor RMSNorm reconstruction differs in raw BF16 bits")
        trace.stock = output.detach()
        trace.used = output if patch_out is None else scatter(torch, output, b, patch_out)
        return None if patch_out is None else trace.used

    def before_head(_module, args):
        require(trace.used is not None and not trace.head_called and len(args) == 1 and
                exact(torch, args[0], pick(trace.used, b)), "Original head did not consume exactly the gathered BF16 states")
        trace.head_called = True

    with ExitStack() as scope:
        edited = None
        if pre_values is not None:
            edited = scope.enter_context(FixedPredecessorEdit(dec, SITE, b, pre_values, pre_expected))
        # Original E225 prehook must be first for recomputed arms.
        hooks = (norm.register_forward_pre_hook(before_norm, with_kwargs=True), norm.register_forward_hook(after_norm),
                 head.register_forward_pre_hook(before_head))
        for h in hooks:
            scope.callback(h.remove)
        logits = dec.logits(b, mode)
        if edited is not None:
            require(edited.called == 1 and edited.nontarget_exact, "Inherited E225 pre-hook failed")
    require(trace.head_called and trace.used is not None and logits.shape[0] == len(row) and logits.ndim == 2 and
            logits.dtype == torch.bfloat16 and bool(torch.isfinite(logits).all()),
            "Original finite BF16 vocabulary head did not execute exactly once")
    return logits, trace


def gain_difference(torch, patch, gamma, prior, new, frozen, recomputed):
    a = patch.double() * prior.double()
    b = patch.double() * new.double()
    intended = patch.double() * (new.double() - prior.double())
    exact_error = float(((b-a)-intended).abs().max())
    scale = max(1., float(a.abs().max()), float(b.abs().max()))
    require(exact_error <= (2. ** -50) * scale, "Exact gain-change algebra fixture violated float64 tolerance")
    intended = intended * gamma.double()
    actual = recomputed.double() - frozen.double()
    ratio = new.double() / prior.double()
    return {"gain_ratio_min": float(ratio.min()), "gain_ratio_max": float(ratio.max()),
            "gain_ratio_minus_one_rms": rms(ratio - 1), "actual_normalized_gain_change_rms": rms(actual),
            "ideal_after_gamma_gain_change_rms": rms(intended),
            "actual_minus_ideal_bf16_pipeline_rms": rms(actual - intended),
            "pre_cast_gain_decomposition_max_abs_error": exact_error,
            "raw_frozen_recomputed_changed": int((frozen.contiguous().view(torch.int16) !=
                                                  recomputed.contiguous().view(torch.int16)).sum())}


def frozen_output(dec, b, original_input, old_gain, patch):
    torch = dec.torch
    with torch.inference_mode(), dec.precision():
        return pick(normalized(torch, scatter(torch, original_input, b, patch), dec.model.model.norm.weight, old_gain), b)


def suite(dec, b, limits):
    torch = dec.torch
    norm = dec.model.model.norm
    head = dec.model.lm_head
    require(type(head) is torch.nn.Linear and head.bias is None and head.weight.dtype == torch.bfloat16 and
            norm.weight.dtype == torch.bfloat16 and norm.variance_epsilon > 0 and not dec.model.training,
            "Untouched final gamma or bias-free BF16 head is unavailable")
    baseline, output = {}, {k: {} for k in ARMS}
    checks = dict.fromkeys(("live_full_norm_raw", "live_gathered_head_raw", "no_hook_raw",
                            "pre_noop_raw", "post_noop_raw", "e225_recomputed_raw",
                            "e225_recomputed_scores", "altered_full_norm_raw"), 0)
    for mode in MODES:
        observed, trace = forward(dec, b, mode)
        stock = dec.logits(b, mode)
        require(exact(torch, observed, stock), "Capture-only changed unhooked raw logits")
        prior_values = pick(trace.inputs, b)
        post_values = pick(trace.stock, b)
        pre_noop, _ = apply(dec, SITE, b, mode, "exact_noop", prior_values)
        post_noop, _ = forward(dec, b, mode, patch_out=post_values.float().to(torch.bfloat16),
                               expected_inputs=trace.inputs)
        require(exact(torch, stock, pre_noop) and exact(torch, stock, post_noop),
                "Physical no-op changed raw full vocabulary")
        for key in ("live_full_norm_raw", "live_gathered_head_raw", "no_hook_raw", "pre_noop_raw", "post_noop_raw"):
            checks[key] += 1
        output["no_op"][mode] = reduce(dec, b, stock)
        baseline[mode] = (trace.inputs, trace.old_gain, prior_values, post_values)
    numerics = {}
    for center in CENTERS:
        modes = {g: mode_name(center, g) for g in GRID}
        before = {g: baseline[m][2] for g, m in modes.items()}
        after = {g: baseline[m][3] for g, m in modes.items()}
        pre = plan_edits(torch, before, limits)
        post = plan_edits(torch, after, limits)
        directions = {}
        for which in ("projected", "rotated"):
            gains = []
            for g, m in modes.items():
                x, g0, pre_x, _ = baseline[m]
                pre_patch = getattr(pre, which)[g]
                original_e225, _ = apply(dec, SITE, b, m, pre_patch, pre_x)
                recomputed, new = forward(dec, b, m, pre_values=pre_patch, pre_expected=pre_x)
                require(exact(torch, original_e225, recomputed) and exact(torch, pick(new.inputs, b), pre_patch),
                        "Raw E225 recomputed pre-RMS branch differs")
                q = reduce(dec, b, recomputed)
                require(q == reduce(dec, b, original_e225), "Original E225 generated NLL and greedy components changed")
                output["pre_recomputed_" + which][m] = q
                checks["e225_recomputed_raw"] += 1
                checks["e225_recomputed_scores"] += 1
                checks["altered_full_norm_raw"] += 1

                frozen = frozen_output(dec, b, x, g0, pre_patch)
                f_logits, _ = forward(dec, b, m, patch_out=frozen, expected_inputs=x)
                output["pre_frozen_gain_" + which][m] = reduce(dec, b, f_logits)
                p_logits, _ = forward(dec, b, m, patch_out=getattr(post, which)[g], expected_inputs=x)
                output["post_" + which][m] = reduce(dec, b, p_logits)
                with torch.inference_mode(), dec.precision():
                    gains.append(gain_difference(torch, pre_patch, norm.weight, pick(g0, b), pick(new.old_gain, b),
                                                 frozen, pick(new.stock, b)))
            directions[which] = gains
        numerics[center] = {"pre": pre.telemetry, "post": post.telemetry, "gain_diagnostics": directions}
    require(set(output["no_op"]) == set(MODES) and all(set(output[a]) == set(ACTIVE) for a in ARMS[1:]) and
            all(len(rows) == len(b.counts) for arm in output.values() for rows in arm.values()) and
            all(v == (10 if k in ("live_full_norm_raw", "live_gathered_head_raw", "no_hook_raw", "pre_noop_raw", "post_noop_raw")
                       else 16) for k, v in checks.items()), "Incomplete blind arm, predecessor or exact-check denominator")
    return output, {"target_steps": len(b.gold), "hidden_width": norm.weight.numel(), "full_shape": list(b.ids.shape),
                    "all_numeric_gates": all(n[q]["live_numerical_gate_passed"] for n in numerics.values() for q in ("pre", "post")),
                    "parity_counts": checks, "by_blind_center": numerics}
