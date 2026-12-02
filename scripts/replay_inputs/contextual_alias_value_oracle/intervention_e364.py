"""Stock-read observer and two local, checked interventions for E364."""
from dataclasses import dataclass
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F

from source_e364 import WIDTH, BATCH, BIT_POSITIONS, require


HEADS, DIM, MODEL_DIM = 4, 8, 32
SCALE = 2.8284271247461903
MODES = ("stock", "early_target", "early_sham", "late_target", "late_sham",
         "opposite_target_bit", "quiet_nonrequested_bit")
MAX_CAST_RELATIVE = 2e-6
GEOMETRY_FIELDS = ("early_target_sham_pre_norm_delta_l2", "late_target_sham_pre_norm_delta_l2",
                   "early_target_sham_post_norm_delta_l2", "late_target_sham_post_norm_delta_l2")


def exact(left, right):
    return (left.shape == right.shape and left.dtype == right.dtype
            and bool(torch.equal(left.detach().contiguous().view(torch.uint8),
                                 right.detach().contiguous().view(torch.uint8))))


def packed(values):
    return values.detach().double().cpu().numpy().copy()


def checked_float(values, shape, dtype=None):
    require(type(values) is torch.Tensor and values.shape == shape and values.is_floating_point()
            and (dtype is None or values.dtype == dtype) and bool(torch.isfinite(values).all()),
            "E364_tensor_shape_dtype_or_finiteness")


class FunctionalProxy:
    def __init__(self, intercept):
        self.scaled_dot_product_attention = intercept

    def __getattr__(self, name):
        return getattr(F, name)


@dataclass
class Captured:
    logits: torch.Tensor
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    selected_v: torch.Tensor
    sham_v: torch.Tensor
    read: torch.Tensor
    attention_residual: torch.Tensor
    ff: torch.Tensor
    extra: torch.Tensor
    terminal_unedited: torch.Tensor
    terminal: torch.Tensor
    features: torch.Tensor


def select(values, positions):
    require(values.shape == (BATCH, HEADS, WIDTH, DIM)
            and positions.shape == (BATCH,) and positions.dtype == torch.long
            and positions.device == values.device and bool(((positions >= 0) & (positions < WIDTH)).all()),
            "E364_selection_geometry")
    return values[torch.arange(BATCH, device=values.device), 0, positions]


def replace_last_active(read, values):
    require(read.shape == (BATCH, HEADS, WIDTH, DIM) and values.shape == (BATCH, DIM)
            and read.dtype == values.dtype and read.device == values.device,
            "E364_edit_shape_or_dtype")
    edited = read.clone(memory_format=torch.preserve_format)
    edited[:, 0, -1] = values
    require(edited.stride() == read.stride() and exact(edited[:, 0, -1], values)
            and exact(edited[:, 1:], read[:, 1:]) and exact(edited[:, 0, :-1], read[:, 0, :-1]),
            "E364_read_absolute_locality_or_layout")
    return edited


def replay_delta(terminal, delta):
    require(terminal.shape == delta.shape == (BATCH, MODEL_DIM) and
            terminal.dtype in (torch.float32, torch.bfloat16) and delta.dtype == torch.float64
            and terminal.device == delta.device and bool(torch.isfinite(delta).all()),
            "E364_late_delta_geometry")
    value = (terminal.double() + delta).to(terminal.dtype)
    # Retain signed zero and all preexisting bits at identically zero components.
    result = torch.where(delta == 0, terminal, value)
    require(exact(result[delta == 0], terminal[delta == 0]), "E364_late_zero_cells_not_exact")
    return result


@contextmanager
def instrumentation(base, model, target, sham, *, new_read=None, late_delta=None):
    require(new_read is None or late_delta is None, "E364_combined_interventions_unregistered")
    require(base.F is F and len(model.blocks) == 2 and all("forward" not in b.attn.__dict__ for b in model.blocks),
            "E364_inherited_attention_connection_changed")
    block = model.blocks[1]
    aux = model.memory_layers[1] if model.bank else model.extras[1]
    require(model.lm_head.bias is None and model.lm_head.weight.shape == (2, MODEL_DIM),
            "E364_inherited_two_class_bias_free_head_changed")
    state = {}
    handles = []
    old_attn = block.attn.forward

    def setonce(k, v):
        require(k not in state, "E364_duplicate_tap")
        state[k] = v.detach()

    def attention(x):
        require(base.F is F, "E364_attention_namespace_nested")
        def dispatch(q, k, v, *args, **kwargs):
            require(not args and kwargs == {"is_causal": True, "scale": SCALE}
                    and q.dtype in (torch.float32, torch.bfloat16)
                    and q.shape == k.shape == v.shape == (BATCH, HEADS, WIDTH, DIM)
                    and q.dtype == k.dtype == v.dtype, "E364_stock_SDPA_argument_changed")
            # Same stock operator with original pointers. Intervention is strictly post-SDPA.
            read = F.scaled_dot_product_attention(q, k, v, **kwargs)
            setonce("q", q)
            setonce("k", k)
            setonce("v", v)
            setonce("selected_v", select(v, target))
            setonce("sham_v", select(v, sham))
            setonce("read", read)
            return read if new_read is None else replace_last_active(read, new_read)
        base.F = FunctionalProxy(dispatch)
        try:
            return old_attn(x)
        finally:
            base.F = F

    def before_residual(_, args):
        require(len(args) == 1, "E364_attention_residual_tap")
        setonce("attention_residual", args[0])

    def output_hook(k):
        def tap(_, args, output):
            setonce(k, output)
        return tap

    def before_norm(_, args):
        require(len(args) == 1 and args[0].shape == (BATCH, MODEL_DIM),
                "E364_original_last_readout_shape_changed")
        setonce("terminal_unedited", args[0])
        result = args[0] if late_delta is None else replay_delta(args[0], late_delta)
        setonce("terminal", result)
        if late_delta is not None:
            return (result,)

    block.attn.forward = attention
    try:
        handles.append(block.norm_ff.register_forward_pre_hook(before_residual))
        handles.append(block.ff.register_forward_hook(output_hook("ff")))
        handles.append(aux.register_forward_hook(output_hook("extra")))
        handles.append(model.final_norm.register_forward_pre_hook(before_norm))
        handles.append(model.final_norm.register_forward_hook(output_hook("features")))
        yield state
    finally:
        for handle in handles:
            handle.remove()
        del block.attn.forward
        require(base.F is F and all("forward" not in b.attn.__dict__ for b in model.blocks),
                "E364_failed_to_restore_original_model_dispatch")


@torch.inference_mode()
def capture(base, model, tokens, target, sham, *, new_read=None, late_delta=None):
    with instrumentation(base, model, target, sham, new_read=new_read, late_delta=late_delta) as taps:
        result = model(tokens)
    result = Captured(logits=result, **taps)
    require(result.attention_residual.dtype in (torch.float32, torch.bfloat16)
            and result.terminal.dtype in (torch.float32, torch.bfloat16),
            "E364_actual_residual_dtype_outside_scope")
    checked_float(result.logits, (BATCH, 2))
    checked_float(result.attention_residual, (BATCH, WIDTH, MODEL_DIM))
    checked_float(result.features, (BATCH, MODEL_DIM))
    checked_float(result.selected_v, (BATCH, DIM))
    return result


def scaled_residual_error(theoretical, measured, *reference):
    error = (theoretical - measured).abs().amax().item()
    scale = max(1., *(float(r.detach().double().abs().amax()) for r in reference))
    require(error <= MAX_CAST_RELATIVE * scale, "E364_residual_accounting_outside_fp32_bound")
    return error / scale


def check_early(stock, other):
    require(all(exact(getattr(stock, s), getattr(other, s))
                for s in ("q", "k", "v", "selected_v", "sham_v", "read"))
            and all(exact(getattr(stock, s)[:, :-1], getattr(other, s)[:, :-1])
                    for s in ("attention_residual", "ff", "extra")), "E364_nonintervened_upstream_or_earlier_rows_moved")
    return other.attention_residual[:, -1].double() - stock.attention_residual[:, -1].double()


def check_late(stock, other, delta):
    require(all(exact(getattr(stock, s), getattr(other, s)) for s in
                ("q", "k", "v", "selected_v", "sham_v", "read", "attention_residual",
                 "ff", "extra", "terminal_unedited")),
            "E364_late_path_changed_an_earlier_operator")
    actual = other.terminal.double() - stock.terminal.double()
    return scaled_residual_error(delta, actual, other.terminal, stock.terminal, delta)


def margin(logits):
    return logits[:, 1].double() - logits[:, 0].double()


def check_affine(model, panel):
    # Autocast Q/K/V and head may reduce to BF16. Check the operands actually
    # used by the inherited bias-free output projection's common numeric path.
    predicted, actual = {}, {}
    for name, observed in panel.items():
        x = observed.features.to(observed.logits.dtype).double()
        w = model.lm_head.weight.detach().to(observed.logits.dtype).double()
        logits = x @ w.T
        physical = observed.logits.double()
        product_budget = (x.abs() @ w.abs().T)
        rounding_budget = (torch.finfo(observed.logits.dtype).eps * (physical.abs() + logits.abs())
                           + 4e-6 * product_budget
                           + torch.finfo(observed.logits.dtype).tiny)
        require(bool(((physical-logits).abs() <= rounding_budget).all()),
                "E364_original_two_class_affine_reconstruction_exceeded_rounding")
        predicted[name], actual[name] = logits, physical
    head = model.lm_head.weight.detach().to(panel["stock"].logits.dtype).double()
    direction = head[1] - head[0]
    use = ("early_target", "early_sham", "late_target", "late_sham")
    casted = {key: panel[key].features.to(panel[key].logits.dtype).double() for key in use}
    changes = {}
    for case in ("early","late"):
        t, s = f"{case}_target", f"{case}_sham"
        feature_loss = (casted[t] - casted[s]) @ direction
        expect = margin(predicted[t]) - margin(predicted[s])
        scaled_residual_error(expect, feature_loss, predicted[t], predicted[s])
        changes[f"{case}_normalized_head_margin_error_max_abs"] = float(
            (feature_loss - (margin(actual[t]) - margin(actual[s]))).abs().amax())
    return changes


def original_rank(capture, target):
    q, k = packed(capture.q[:, 0, -1]), packed(capture.k[:, 0])
    scores = np.sum(q[:, None, :] * k, axis=-1, dtype=np.float64) * SCALE
    paired = scores[np.arange(BATCH), target]
    bits = scores[:, BIT_POSITIONS]
    same = scores == paired[:, None]
    better = scores > paired[:, None]
    require(np.all(same.sum(axis=1) >= 1) and np.isfinite(scores).all(),
            "E364_rank_reference_not_finite_or_target_not_in_mask")
    stable = scores - scores.max(axis=1, keepdims=True)
    denominator = np.exp(stable).sum(axis=1)
    return {"rank_all_48": 1 + better.sum(axis=1),
            "strict_top_all_48": ((scores >= paired[:,None]).sum(axis=1) == 1),
            "strict_top_all_6_bits": ((bits >= paired[:,None]).sum(axis=1) == 1),
            "ties_at_target_all_48": (same.sum(axis=1) > 1),
            "ties_at_target_all_6_bits": ((bits == paired[:,None]).sum(axis=1) > 1),
            "target_probability_all_48": np.exp(paired - scores.max(axis=1)) / denominator}


def coordinates(batch, old, device):
    x, y, t, s, q, i = (old.tensor(a, device) for a in
                         (batch.wires, batch.quiet_wires, batch.target, batch.sham_address,
                          batch.sham_value, batch.partner))
    require(x.shape == y.shape == (BATCH, WIDTH) and all(v.shape == (BATCH,) for v in (t,s,q,i))
            and bool(torch.isin(t, torch.as_tensor(BIT_POSITIONS,device=device)).all())
            and bool((t != s).all()) and bool((t != q).all())
            and bool(((i >= 0) & (i < BATCH)).all()) and bool(torch.unique(i).numel() == BATCH),
            "E364_input_or_local_donor_geometry")
    return x, y, t, s, q, i


@torch.inference_mode()
def calibration_batch(batch, old, base, model, device):
    x, _, t, s, _, i = coordinates(batch, old, device)
    with old.numerics(device):
        entry = capture(base, model, x, t, s)
    return packed(entry.selected_v) - packed(entry.selected_v[i])


@torch.inference_mode()
def assessment_batch(batch, old, base, model, device):
    x, quiet, target, sham, qpos, partner = coordinates(batch, old, device)
    with old.numerics(device):
        native = model(x)
        repeated = model(x)
        raw = capture(base, model, x, target, sham)
        qdonor = capture(base, model, quiet, target, sham)
        wanted = torch.bfloat16 if device == "cuda" else torch.float32
        require(raw.read.dtype == raw.selected_v.dtype == raw.q.dtype == raw.k.dtype == raw.v.dtype == wanted
                and exact(native, repeated) and exact(native, raw.logits), "E364_exact_native_capture_repeat_failed")
        identity = capture(base, model, x, target, sham, new_read=raw.read[:,0,-1].clone())
        require(exact(identity.logits, raw.logits) and exact(identity.terminal, raw.terminal)
                and exact(identity.features, raw.features), "E364_stock_read_copy_changed_bits")
        zero = check_early(raw, identity)
        require(bool((zero == 0).all()), "E364_read_copy_changed_residual")
        late_identity = capture(base, model, x, target, sham, late_delta=zero)
        require(exact(late_identity.logits, raw.logits) and exact(late_identity.terminal, raw.terminal)
                and exact(late_identity.features, raw.features) and check_late(raw, late_identity, zero) == 0.,
                "E364_late_zero_delta_changed_bits")
        # An eligible later sham must be causally invisible to the earlier value.
        later = qpos > target
        require(exact(qdonor.selected_v[later], raw.selected_v[later]),
                "E364_later_nonrequested_donor_moved_earlier_V")
        states = {"stock": raw}
        for name, value in (("early_target",raw.selected_v), ("early_sham",raw.sham_v),
                            ("opposite_target_bit",raw.selected_v[partner]),
                            ("quiet_nonrequested_bit",qdonor.selected_v)):
            states[name] = capture(base, model, x, target, sham, new_read=value)
        deltas = {k.removeprefix("early_"):check_early(raw,y)
                  for k,y in states.items() if k.startswith("early_")}
        for name in ("opposite_target_bit","quiet_nonrequested_bit"):
            check_early(raw,states[name])
        require(exact(states["quiet_nonrequested_bit"].logits[later], states["early_target"].logits[later]),
                "E364_later_q_sham_invisiblity_did_not_preserve_native_output")
        cast_errors = []
        for name, delta in deltas.items():
            k = f"late_{name}"
            states[k] = capture(base, model, x, target, sham, late_delta=delta)
            cast_errors.append(check_late(raw, states[k], delta))
        affine = check_affine(model, states)
    a, b = states["early_target"], states["early_sham"]
    ta, tb = states["late_target"], states["late_sham"]
    measured = (a.terminal.double() - b.terminal.double()) - (ta.terminal.double() - tb.terminal.double())
    a_residual = (a.ff[:, -1].double() - b.ff[:, -1].double()) + (a.extra[:, -1].double() - b.extra[:, -1].double())
    error = scaled_residual_error(a_residual, measured, a.terminal, b.terminal, ta.terminal, tb.terminal, a_residual)
    geometry = {label: np.linalg.norm(packed(getattr(states[f"{phase}_target"], tap))
                                       - packed(getattr(states[f"{phase}_sham"], tap)),axis=1)
                for label,phase,tap in zip(GEOMETRY_FIELDS,("early","late","early","late"),
                                           ("terminal","terminal","features","features"),strict=True)}
    return {"logits": {k: packed(states[k].logits) for k in MODES}, "rank": original_rank(raw, batch.target),
            "geometry": geometry, "paired_v_displacement": packed(raw.selected_v) - packed(raw.selected_v[partner]),
            "v_norm": np.linalg.norm(packed(raw.selected_v),axis=1),
            "accounting": {"late_delta_max_rel_error": max(cast_errors),
                           "mediator_max_rel_error": error, **affine}}
