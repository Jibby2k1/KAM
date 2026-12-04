"""Observe and replay the actual live-token adapter value, O map and residual write."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn

from even_intervention import same_words
from fixed_support_read import Crossover, crossover
from route_observation import NativeRead, ObserveNativeRead, _ReadOps


PRODUCTS = (torch.ops.aten.bmm.default, torch.ops.aten.matmul.default)


def _copy_layout(tensor):
    """Copy native strides and storage offset before writing the final row."""
    offset = tensor.storage_offset()
    if offset:
        span = 1 + offset + sum((size - 1) * step for size, step in zip(tensor.shape, tensor.stride(), strict=True))
        storage = tensor.new_empty((span,))
        copied = storage.as_strided(tensor.shape, tensor.stride(), offset)
    else:
        copied = torch.empty_strided(tensor.shape, tensor.stride(), dtype=tensor.dtype, device=tensor.device)
    return copied.copy_(tensor)


def _layout(tensor):
    return tensor.shape, tensor.stride(), tensor.storage_offset(), tensor.dtype, tensor.device


@dataclass(frozen=True)
class _Precision:
    device: str
    enabled: bool
    dtype: torch.dtype
    cache: bool
    matmul: str
    tf32: bool

    @classmethod
    def capture(cls, device):
        return cls(device, torch.is_autocast_enabled(device), torch.get_autocast_dtype(device),
                   torch.is_autocast_cache_enabled(), torch.get_float32_matmul_precision(),
                   torch.backends.cuda.matmul.allow_tf32)

    def require_matmul(self):
        if (torch.get_float32_matmul_precision() != self.matmul
                or torch.backends.cuda.matmul.allow_tf32 != self.tf32):
            raise ValueError("native FP32 matmul precision changed after capture")

    def projection_context(self):
        return torch.autocast(self.device, enabled=self.enabled, dtype=self.dtype, cache_enabled=self.cache)


class _WriteOps(_ReadOps):
    def __init__(self):
        super().__init__()
        self.projection_started = False
        self.product = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = super().__torch_dispatch__(func, types, args, kwargs)
        if func in PRODUCTS and self.topk is not None and not self.projection_started:
            if self.routed is None or self.product is not None or kwargs or len(args) != 2:
                raise ValueError("unexpected native FP32 value-product schedule")
            left, right = args
            if (left.ndim not in (3, 4) or right.ndim != left.ndim
                    or any(tensor.dtype != torch.float32 for tensor in (left, right, result))):
                raise ValueError("the native value product changed layout or FP32 precision")
            self.product = func, left.detach(), right.detach(), result.detach()
        return result


@dataclass(frozen=True)
class Projection:
    out_input: torch.Tensor
    up: torch.Tensor
    issued: torch.Tensor
    residual: torch.Tensor


@dataclass(frozen=True)
class NativeWrite:
    route: NativeRead
    final_weights: torch.Tensor
    final_value: torch.Tensor
    final_out_input: torch.Tensor
    final_up: torch.Tensor
    final_x: torch.Tensor
    final_residual: torch.Tensor
    _adapter: nn.Module
    _precision: _Precision
    _op: object
    _weights: torch.Tensor
    _bank: torch.Tensor
    _result_layout: tuple
    _out_input: torch.Tensor
    _up: torch.Tensor
    _x: torch.Tensor
    _residual: torch.Tensor

    @property
    def _weight_shape(self):
        batch, heads, tokens = self.route.scores.shape
        return batch, heads, tokens, tokens

    @torch.inference_mode()
    def value_read(self, final_weights, bank):
        """Replay final probabilities in the actual full native GEMM operand."""
        self._precision.require_matmul()
        if not same_words(bank, self.route.values):
            raise ValueError("the native GEMM received changed value-bank words")
        if (final_weights.shape != self.final_weights.shape or final_weights.dtype != torch.float32
                or final_weights.device != self._weights.device or not torch.isfinite(final_weights).all()):
            raise ValueError("the final probability words do not match the captured native geometry")

        operand = _copy_layout(self._weights)
        # Grouping the leading native batch/head axes is only a view. Assign
        # through it so the lowered operand keeps its original memory layout.
        logical = operand.view(*self._weight_shape)
        logical[..., -1, :] = final_weights
        if _layout(operand) != _layout(self._weights):
            raise ValueError("the hybrid changed the physical GEMM operand layout")
        with torch.autocast(self._precision.device, enabled=False):
            replay = self._op(operand, self._bank)
        if _layout(replay) != self._result_layout:
            raise ValueError("the replay changed the physical FP32 GEMM result layout")
        return replay.view(*self._weight_shape[:-1], -1)[..., -1, :].clone()

    @torch.inference_mode()
    def project(self, final_value) -> Projection:
        """Issue the hybrid final value through native full-shape O and add."""
        self._precision.require_matmul()
        if (final_value.shape != self.final_value.shape or final_value.dtype != torch.float32
                or final_value.device != self._out_input.device or not torch.isfinite(final_value).all()):
            raise ValueError("the hybrid value does not match the captured final FP32 result")
        out_input = _copy_layout(self._out_input)
        out_input[:, -1, :] = final_value.to(out_input.dtype).reshape(out_input.size(0), -1)
        if _layout(out_input) != _layout(self._out_input):
            raise ValueError("the hybrid changed the physical O-projection input layout")
        with self._precision.projection_context():
            up = self._adapter.up(self._adapter.out(out_input))
            issued = up.to(self._x.dtype)
            residual = self._x + issued
        if (_layout(up) != _layout(self._up) or _layout(residual) != _layout(self._residual)
                or not same_words(up[:, :-1], self._up[:, :-1])
                or not same_words(residual[:, :-1], self._residual[:, :-1])
                or not torch.isfinite(up).all() or not torch.isfinite(residual).all()):
            raise ValueError("the hybrid O or residual replay changed earlier words or native layout")
        return Projection(*(tensor[:, -1].clone() for tensor in (out_input, up, issued, residual)))

    def require_anchor(self, replay, projection):
        pairs = ((self.final_weights, replay.weights), (self.final_value, replay.value),
                 (self.final_out_input, projection.out_input), (self.final_up, projection.up),
                 (self.final_up.to(self.final_x.dtype), projection.issued),
                 (self.final_residual, projection.residual))
        if not all(same_words(native, replayed) for native, replayed in pairs):
            raise ValueError("stock or odd replay drifted from exact native probability/value/O/residual words")


def _bind(adapter, route, ops, precision, x, out_input, up, residual):
    if ops.product is None or out_input is None or up is None:
        raise ValueError("the native value/O projection schedule was incomplete")
    operation, weights, bank, result = ops.product
    batch, heads, keys = route.scores.shape
    width = route.values.size(-1)
    dimension = width // heads
    allowed_shapes = ((batch * heads, keys, keys), (batch, heads, keys, keys))
    if (width % heads or weights.shape not in allowed_shapes
            or bank.shape != (*weights.shape[:-2], keys, dimension)
            or result.shape != (*weights.shape[:-1], dimension)
            or out_input.shape != (batch, keys, width) or out_input.dtype != torch.bfloat16
            or x.ndim != 3 or x.shape[:2] != (batch, keys)
            or up.shape != x.shape or up.dtype != torch.bfloat16 or residual.shape != x.shape
            or residual.dtype != x.dtype):
        raise ValueError("native value, BF16 O input or residual tensor geometry changed")
    expected_bank = route.values.unflatten(-1, (heads, dimension)).transpose(1, 2).float().reshape_as(bank)
    if not same_words(bank, expected_bank):
        raise ValueError("native FP32 value operand does not match observed projected V")
    grouped_weights = weights.view(batch, heads, keys, keys)
    grouped_result = result.view(batch, heads, keys, dimension)
    if (not torch.isfinite(weights).all() or not torch.isfinite(result).all()
            or not torch.isfinite(up).all() or not torch.isfinite(residual).all()
            or (grouped_weights[..., -1, :][~route.selected] != 0.).any()
            or not same_words(grouped_result.bfloat16().transpose(1, 2).reshape_as(out_input), out_input)
            or not same_words(x + up.to(x.dtype), residual)):
        raise ValueError("exact native FP32/BF16/read-to-residual capture did not reproduce")

    return NativeWrite(
        route, grouped_weights[..., -1, :].clone(), grouped_result[..., -1, :].clone(),
        *(tensor[:, -1].clone() for tensor in (out_input, up, x, residual)),
        adapter, precision, operation, weights, bank, _layout(result),
        *(_copy_layout(tensor) for tensor in (out_input, up, x, residual)),
    )


class ObserveNativeWrite(ObserveNativeRead):
    """Scope observation to the registered live-token adapter with no forward edit."""

    def __init__(self, adapter):
        super().__init__(adapter)
        if any(not isinstance(getattr(adapter, name, None), nn.Linear) for name in ("out", "up")):
            raise ValueError("the observer requires the actual live-token out and up projections")
        self.frame = {}

    def _begin(self, _module, args):
        if (self.ops is not None or self.kv is not None or self.frame or len(args) != 1
                or self.adapter.cache_enabled or self.adapter.cache is not None):
            raise RuntimeError("reentrant, cached or nonnative adapter write")
        x, = args
        self.frame = {"x": x.detach(), "precision": _Precision.capture(x.device.type)}
        self.ops = _WriteOps()
        self.ops.__enter__()

    def _observe_out_input(self, _module, args):
        if self.ops is None or self.ops.product is None or "out" in self.frame or len(args) != 1:
            raise RuntimeError("the observer did not see exactly one value product before the O projection")
        self.ops.projection_started = True
        self.frame["out"] = args[0].detach()

    def _observe_up(self, _module, _args, output):
        if "out" not in self.frame or "up" in self.frame:
            raise RuntimeError("the observer did not see exactly one native up projection")
        self.frame["up"] = output.detach()

    def _end(self, module, args, output):
        ops, frame = self.ops, self.frame
        self.frame = {}
        super()._end(module, args, output)
        if ops is not None and output is not None:
            route, self.last = self.last, None
            self.calls -= 1
            self.last = _bind(self.adapter, route, ops, frame["precision"], frame["x"],
                              frame.get("out"), frame.get("up"), output)
            self.calls += 1

    @contextmanager
    def installed(self):
        with super().installed():
            handles = []
            try:
                handles.append(self.adapter.out.register_forward_pre_hook(self._observe_out_input))
                handles.append(self.adapter.up.register_forward_hook(self._observe_up))
                yield self
            finally:
                self.frame = {}
                for handle in reversed(handles):
                    handle.remove()


@dataclass(frozen=True)
class NativeCrossover:
    read: Crossover
    stock: Projection
    odd: Projection
    odd_on_stock: Projection
    stock_on_odd: Projection


def anchored_crossover(stock: NativeWrite, odd: NativeWrite) -> NativeCrossover:
    """Anchor crossed reads outside the capture scopes of the two endpoints."""
    if (stock._adapter is not odd._adapter or stock._precision != odd._precision
            or stock._op is not odd._op or _layout(stock._weights) != _layout(odd._weights)
            or _layout(stock._bank) != _layout(odd._bank) or not same_words(stock._bank, odd._bank)
            or stock._result_layout != odd._result_layout or not same_words(stock._x, odd._x)
            or any(_layout(left) != _layout(right) for left, right in
                   ((stock._x, odd._x), (stock._out_input, odd._out_input), (stock._up, odd._up)))):
        raise ValueError("stock and odd did not capture one exact matched native GEMM and adapter input")
    reads = crossover(stock.route, odd.route, value_read=stock.value_read)
    if not same_words(odd.value_read(odd.final_weights, odd.route.values), odd.final_value):
        raise ValueError("odd full-shape reference failed to reproduce the native FP32 value words")
    stock_projection, odd_projection = stock.project(reads.stock.value), odd.project(reads.odd.value)
    stock.require_anchor(reads.stock, stock_projection)
    odd.require_anchor(reads.odd, odd_projection)
    on_stock = odd.project(reads.odd_on_stock.value)
    on_odd = stock.project(reads.stock_on_odd.value)
    stable = reads.stable.all(-1)
    for native, crossed in ((stock_projection, on_odd), (odd_projection, on_stock)):
        for field in ("out_input", "up", "issued", "residual"):
            if not same_words(getattr(native, field)[stable], getattr(crossed, field)[stable]):
                raise ValueError("a wholly stable batch row changed its represented O or residual words")
    return NativeCrossover(reads, stock_projection, odd_projection, on_stock, on_odd)
