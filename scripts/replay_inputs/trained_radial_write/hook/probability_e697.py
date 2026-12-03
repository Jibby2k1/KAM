"""Physically issue a new probability row in the sealed eager FP32 KAM graph."""

from contextlib import ExitStack
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.utils._python_dispatch import TorchDispatchMode

from attention_e697 import (
    HeadCapture, _last_block, _read, _watch_residual, require, same_bits,
)


@dataclass(frozen=True, repr=False, eq=False)
class ProbabilityContinuation:
    logits: Tensor
    issued_probabilities: Tensor
    issued_values: Tensor
    original_probability_mass: Tensor
    issued_probability_mass: Tensor
    issued_head: Tensor
    native_value_head: Tensor
    realized_delta: Tensor
    pre_output_context: Tensor
    post_attention_residual: Tensor
    readout_input: Tensor
    max_lifted_write_error: Tensor
    native_clone: bool
    exact_clone_rows: Tensor
    exact_unchanged_head_rows: Tensor
    exact_offband_context: bool
    exact_offrow_residual: bool
    traced_fp32_contraction: bool
    values_overridden: bool


def _row_bits(left, right):
    require(left.shape == right.shape and left.dtype == right.dtype,
            "row-bit check differs in shape or dtype")
    batch = left.shape[0]
    return (left.contiguous().view(torch.uint8).reshape(batch, -1)
            == right.contiguous().view(torch.uint8).reshape(batch, -1)).all(dim=-1)


class _LastValueRead(TorchDispatchMode):
    """Observe the last value contraction and optionally issue a query-local V control."""

    def __init__(self, state, attention, override):
        super().__init__()
        batch, length = state.allowed.shape
        heads, width = attention.num_heads, attention.head_dim
        self.state = state
        self.override = override
        self.positions = state.query_positions
        self.batch = torch.arange(batch, device=self.positions.device)
        self.shapes = {
            ((batch, heads, length, length), (batch, heads, length, width)),
            ((batch * heads, length, length), (batch * heads, length, width)),
        }
        self.flat_head_indices = self.batch * heads
        self.expected_calls = len(state._model.blocks)
        self.calls = 0
        self.projected_values = None
        self.sent_probabilities = None
        self.consumed_probabilities = None
        self.consumed_values = None
        self.native_value_head = None
        self.selected_head = None

    def head(self, tensor):
        if tensor.ndim == 4:
            return tensor[:, 0]
        return tensor[self.flat_head_indices]

    def at_query(self, tensor):
        if tensor.ndim == 4:
            return tensor[self.batch, 0, self.positions]
        return tensor[self.flat_head_indices, self.positions]

    def replace_values(self, values):
        # Clone the complete physical operand at its actual strides. A plain clone
        # can compact the gaps in a V view and change the kernel's layout.
        alternate = torch.empty_strided(
            values.shape, values.stride(), dtype=values.dtype, device=values.device
        )
        alternate.copy_(values)
        if values.ndim == 4:
            alternate[:, 0] = self.override
            other = slice(1, None)
            require(same_bits(alternate[:, other], values[:, other]),
                    "affine value operand changed another head")
        else:
            alternate[self.flat_head_indices] = self.override
            other = torch.ones(len(values), dtype=torch.bool, device=values.device)
            other[self.flat_head_indices] = False
            require(same_bits(alternate[other], values[other]),
                    "affine value operand changed another head")
        require(same_bits(self.head(alternate), self.override), "affine value cast changed the supplied words")
        return alternate

    def __torch_dispatch__(self, operation, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if (operation not in (torch.ops.aten.matmul.default, torch.ops.aten.bmm.default)
                or (tuple(args[0].shape), tuple(args[1].shape)) not in self.shapes):
            return operation(*args, **kwargs)
        self.calls += 1
        if self.calls != self.expected_calls:
            return operation(*args, **kwargs)

        probabilities, values = args[:2]
        require(probabilities.dtype == values.dtype == torch.float32,
                "probability issuance requires actual FP32 contraction operands")
        require(self.projected_values is not None and self.sent_probabilities is not None,
                "value contraction ran without the original value and dropout observations")
        require(same_bits(probabilities, self.sent_probabilities.reshape(probabilities.shape)),
                "consumed probability operand differs from the full issued tensor")
        require(same_bits(values, self.projected_values.reshape(values.shape)),
                "consumed original value operand differs from the native QKV projection")
        original_values = self.head(values)
        require(same_bits(original_values, self.state.contracted_values),
                "last-head stock value operand differs from the frozen capture")
        self.consumed_probabilities = self.at_query(probabilities).detach().clone()
        base = operation(*args, **kwargs)
        self.native_value_head = self.at_query(base).detach().clone()
        if self.override is None:
            self.consumed_values = original_values.detach().clone()
            self.selected_head = self.native_value_head
            return base

        alternate = self.replace_values(values)
        projected = operation(probabilities, alternate, *args[2:], **kwargs)
        self.consumed_values = self.head(alternate).detach().clone()
        self.selected_head = self.at_query(projected).detach().clone()
        spliced = base.clone()
        if spliced.ndim == 4:
            spliced[self.batch, 0, self.positions] = self.selected_head
        else:
            spliced[self.flat_head_indices, self.positions] = self.selected_head
        return spliced


@torch.inference_mode()
def continue_probabilities(state: HeadCapture, new_rows: Tensor, *,
                           values_override: Tensor | None = None) -> ProbabilityContinuation:
    """Issue [B,T] FP32 rows at the original dropout output and read the actual head.

    A supplied [B,T,D] FP32 value operand affects only these local contractions.
    Report represented masses without changing or normalizing the supplied rows.
    """
    require(isinstance(state, HeadCapture) and not state.autocast_bf16
            and state.head_write.dtype == torch.float32,
            "probability issuance requires a frozen eager FP32 head capture")
    model = state._model
    layer = _last_block(model)
    attention = layer.context
    positions = state.query_positions
    if positions.device.type == "cuda":
        require(torch.get_float32_matmul_precision() == "highest"
                and not torch.backends.cuda.matmul.allow_tf32,
                "turn off TF32 for frozen probability issuance")
    require(isinstance(new_rows, Tensor) and new_rows.shape == state.probabilities.shape
            and new_rows.dtype == torch.float32 and new_rows.device == positions.device
            and bool(torch.isfinite(new_rows).all()),
            "new_rows must be finite on-device FP32 [batch, sequence]")
    require(same_bits(new_rows.masked_select(~state.allowed),
                      state.probabilities.masked_select(~state.allowed)),
            "new_rows changed original masked probability bits")
    clone_probabilities = _row_bits(new_rows, state.probabilities)
    changed_allowed = state.allowed & ~clone_probabilities[:, None]
    require(bool((new_rows.masked_select(changed_allowed) > 0).all()),
            "a changed probability row has a nonpositive unmasked weight")
    if values_override is not None:
        require(isinstance(values_override, Tensor) and values_override.shape == state.values.shape
                and values_override.dtype == torch.float32 and values_override.device == positions.device
                and bool(torch.isfinite(values_override).all()),
                "values_override must be finite on-device FP32 [batch, sequence, head width]")
        values_override = values_override.detach().clone()
    requested = new_rows.detach().clone()
    original_mass = state.probabilities.to(torch.float64).sum(dim=1)
    requested_mass = requested.to(torch.float64).sum(dim=1)
    require(bool((original_mass > 0).all()) and bool((requested_mass > 0).all()),
            "probability mass must be positive")

    tracer = _LastValueRead(state, attention, values_override)
    batch, length = state.allowed.shape
    b = tracer.batch
    residual = []
    context = []
    scores_checked = []

    def watch_projection(_module, _args, output):
        require(tracer.projected_values is None, "unexpected repeated final QKV projection")
        shaped = output.view(batch, length, 3, attention.num_heads, attention.head_dim)
        tracer.projected_values = shaped[:, :, 2].transpose(1, 2).detach()

    def watch_scores(_module, _args, output):
        require(not scores_checked and same_bits(output[b, 0, positions], state.scores),
                "untouched proximal scores differ from the frozen capture")
        scores_checked.append(True)

    def replace_drop(_module, _args, output):
        require(tracer.sent_probabilities is None and output.dtype == torch.float32,
                "unexpected repeated or non-FP32 final dropout output")
        before = output[b, 0, positions]
        require(same_bits(before, state.probabilities),
                "untouched dropout differs from the native capture")
        after = output.clone()
        after[b, 0, positions] = requested
        outside = after.clone()
        outside[b, 0, positions] = before
        require(same_bits(outside, output), "probability edit altered another row or head")
        tracer.sent_probabilities = after
        return after

    def watch_context(_module, args):
        require(not context and len(args) == 1, "unexpected repeated output projection")
        context.append(args[0].detach().clone())

    with ExitStack() as handles:
        handles.callback(attention.qkv.register_forward_hook(watch_projection).remove)
        handles.callback(attention.score.register_forward_hook(watch_scores).remove)
        handles.callback(attention.dropout.register_forward_hook(replace_drop).remove)
        handles.callback(attention.output.register_forward_pre_hook(watch_context).remove)
        handles.callback(_watch_residual(layer, residual).remove)
        with tracer:
            logits, readout = _read(model, state._tokens, positions, False)

    require(tracer.calls == tracer.expected_calls and tracer.selected_head is not None
            and len(context) == len(residual) == len(scores_checked) == 1,
            "original graph did not issue one audited last write")
    actual = context[0][b, positions, :attention.head_dim]
    require(same_bits(actual, tracer.selected_head), "observed value contraction differs from issued head")
    require(same_bits(requested, tracer.consumed_probabilities),
            "selected issued probability words differ from the requested row")

    offband = context[0].clone()
    offband[b, positions, :attention.head_dim] = state.head_write
    require(same_bits(offband, state.pre_output_context), "probability edit altered off-band head words")
    offrow = residual[0].clone()
    offrow[b, positions] = state.post_attention_residual[b, positions]
    require(same_bits(offrow, state.post_attention_residual), "probability edit altered another residual row")

    clone_values = _row_bits(tracer.consumed_values, state.contracted_values)
    exact_clone_rows = clone_probabilities & clone_values
    same_head_rows = _row_bits(actual, state.head_write)
    require(bool(same_head_rows[exact_clone_rows].all()), "physical cloned p/V changed the original head")
    require(same_bits(logits[same_head_rows], state.stock_logits[same_head_rows])
            and same_bits(readout[same_head_rows], state.readout_input[same_head_rows])
            and same_bits(residual[0][b, positions][same_head_rows],
                          state.post_attention_residual[b, positions][same_head_rows]),
            "unchanged selected head altered its original continuation")
    native_clone = bool(exact_clone_rows.all())
    if native_clone:
        require(same_bits(context[0], state.pre_output_context)
                and same_bits(residual[0], state.post_attention_residual)
                and same_bits(logits, state.stock_logits),
                "whole-batch probability clone differs from original forward")

    require(all(bool(torch.isfinite(item).all())
                for item in (actual, context[0], residual[0], logits, readout)), "nonfinite probability continuation")
    effective = tracer.consumed_probabilities.to(torch.float64)
    lifted = (effective[:, :, None] * tracer.consumed_values.to(torch.float64)).sum(dim=1)
    realized = actual.to(torch.float64) - state.head_write.to(torch.float64)
    return ProbabilityContinuation(
        logits=logits, issued_probabilities=tracer.consumed_probabilities,
        issued_values=tracer.consumed_values, original_probability_mass=original_mass,
        issued_probability_mass=effective.sum(dim=1), issued_head=actual,
        native_value_head=tracer.native_value_head, realized_delta=realized,
        pre_output_context=context[0], post_attention_residual=residual[0], readout_input=readout,
        max_lifted_write_error=(lifted - actual.to(torch.float64)).abs().amax(dim=1),
        native_clone=native_clone, exact_clone_rows=exact_clone_rows,
        exact_unchanged_head_rows=same_head_rows, exact_offband_context=True,
        exact_offrow_residual=True, traced_fp32_contraction=True,
        values_overridden=values_override is not None,
    )
