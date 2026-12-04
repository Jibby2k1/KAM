"""Capture or interchange one native adapter-up row without observing attention."""
from contextlib import contextmanager
from dataclasses import dataclass
import math

import torch
from torch import nn


NATIVE_DTYPES = (torch.float32, torch.bfloat16)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same_words(left, right):
    return (left.shape == right.shape and left.dtype == right.dtype and left.device == right.device
            and torch.equal(left.detach().contiguous().view(torch.uint8), right.detach().contiguous().view(torch.uint8)))


def exact_layout(tensor):
    return tensor.shape, tensor.stride(), tensor.storage_offset(), tensor.dtype, tensor.device


def copy_layout(tensor):
    offset = tensor.storage_offset()
    if not offset:
        return torch.empty_strided(tensor.shape, tensor.stride(), dtype=tensor.dtype, device=tensor.device).copy_(tensor)
    storage_size = 1 + offset + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride(), strict=True))
    return tensor.new_empty(storage_size).as_strided(tensor.shape, tensor.stride(), offset).copy_(tensor)


def same_except(left, right, batch, row):
    return all(same_words(a, b) for a, b in ((left[:batch], right[:batch]), (left[batch+1:], right[batch+1:]),
                                            (left[batch, :row], right[batch, :row]), (left[batch, row+1:], right[batch, row+1:])))


def dose(value):
    require(type(value) in (int, float) and math.isfinite(value) and 0. <= value <= 1.,
            "An interpolation dose must be finite and in [0, 1]")
    return float(value)


def mix_up(native, donor, alpha):
    scale = dose(alpha)
    if donor is not None:
        require(isinstance(donor, torch.Tensor) and native.ndim == donor.ndim == 1 and native.shape == donor.shape
                and native.dtype == donor.dtype and native.device == donor.device and bool(torch.isfinite(donor).all()),
                "The donor must be a finite native-shaped up row with the same dtype and device")
    if scale == 0.:
        return native
    require(donor is not None, "A positive dose requires a donor row")
    if scale == 1.:
        return donor
    source = native.double()
    delta = donor.double() - source
    result = (source + scale * delta).to(native.dtype)
    return torch.where(delta == 0., native, result)


def represented_add(incoming, issued_up):
    return incoming + issued_up.to(incoming.dtype)


@dataclass(frozen=True)
class RowWrite:
    batch: int
    row: int
    full_layout: tuple
    incoming: torch.Tensor
    stock_up: torch.Tensor
    issued_up: torch.Tensor
    outgoing: torch.Tensor
    alpha: float


class SingleUpExchange:
    """Observe one forward at an arbitrary row, optionally issuing a matched local edit."""

    def __init__(self, adapter, row, *, batch=0):
        require(isinstance(adapter, nn.Module) and isinstance(getattr(adapter, "up", None), nn.Linear),
                "Expected the native adapter with a linear up projection")
        require(type(row) is int and type(batch) is int and row >= 0 and batch >= 0, "Invalid indexed adapter row")
        self.adapter, self.batch, self.row = adapter, batch, row
        self.last, self.calls = None, 0
        self._active = False
        self._clear()

    def _clear(self):
        self._incoming = self._native = self._issued = None

    def _begin(self, _module, args):
        require(self._incoming is None and self.calls == 0 and len(args) == 1 and isinstance(args[0], torch.Tensor),
                "Expected one clean native adapter call")
        source = args[0]
        require(not torch.is_grad_enabled() and not self.adapter.training and source.ndim == 3
                and self.batch < source.shape[0] and self.row < source.shape[1] and source.dtype in NATIVE_DTYPES
                and bool(torch.isfinite(source).all()), "Require eval/inference with a finite indexed FP32/BF16 residual")
        self._incoming = source.detach()

    def _up(self, _module, _args, output):
        require(self._incoming is not None and self._native is None and isinstance(output, torch.Tensor)
                and output.shape == self._incoming.shape and output.device == self._incoming.device
                and output.dtype in NATIVE_DTYPES and bool(torch.isfinite(output).all()),
                "The native adapter did not emit one finite up result at the input shape")
        self._native = output.detach()
        native_row = self._native[self.batch, self.row]
        incoming = self._incoming[self.batch, self.row]
        if self._reference is not None:
            ref = self._reference
            require(ref.alpha == 0. and (ref.batch, ref.row) == (self.batch, self.row)
                    and ref.full_layout == exact_layout(output) and same_words(ref.incoming, incoming)
                    and same_words(ref.stock_up, native_row) and same_words(ref.issued_up, native_row)
                    and same_words(ref.outgoing, represented_add(incoming, native_row)),
                    "Edited call did not reproduce paired stock input, up or add words")
        edit_row = mix_up(native_row, self._donor, self._alpha)
        if self._alpha == 0.:
            self._issued = self._native
            return None
        changed = copy_layout(output)
        changed[self.batch, self.row] = edit_row
        require(exact_layout(changed) == exact_layout(output) and same_except(changed, output, self.batch, self.row),
                "The up clone changed its native layout or an unrelated row")
        self._issued = changed.detach()
        return changed

    def _end(self, _module, _args, output):
        x, stock, issued = self._incoming, self._native, self._issued
        self._clear()
        if output is None:
            return
        require(x is not None and stock is not None and issued is not None and isinstance(output, torch.Tensor)
                and output.shape == x.shape and output.dtype == x.dtype and output.device == x.device
                and bool(torch.isfinite(output).all()) and same_words(output, represented_add(x, issued)),
                "Native output did not reproduce the expected full represented cast/add")
        xs, su, iu, rs = (tensor[self.batch, self.row].detach().clone() for tensor in (x, stock, issued, output))
        self.last = RowWrite(self.batch, self.row, exact_layout(stock), xs, su, iu, rs, self._alpha)
        self.calls += 1

    @contextmanager
    def installed(self, *, alpha=0., donor=None, reference=None):
        require(not self._active, "This observer is already installed")
        scale = dose(alpha)
        require(reference is None or isinstance(reference, RowWrite), "Invalid stock row reference")
        require(scale == 0. or (reference is not None and donor is not None),
                "A positive edit requires its paired native stock observation and donor")
        self._active, self._alpha, self._donor, self._reference = True, scale, donor, reference
        self.last, self.calls = None, 0
        handles = []
        try:
            handles.append(self.adapter.register_forward_pre_hook(self._begin, prepend=True))
            handles.append(self.adapter.up.register_forward_hook(self._up))
            handles.append(self.adapter.register_forward_hook(self._end, always_call=True))
            yield self
            require(self.calls == 1 and self.last is not None, "The complete adapter call was not observed exactly once")
        except BaseException:
            self.last = None
            raise
        finally:
            for handle in reversed(handles):
                handle.remove()
            self._clear()
            self._active = False
            self._donor = self._reference = None


def outgoing_at(stock, donor, alpha):
    require(stock.alpha == 0. and same_words(stock.stock_up, stock.issued_up)
            and same_words(stock.outgoing, represented_add(stock.incoming, stock.stock_up)),
            "Expected an unedited represented stock reference")
    return represented_add(stock.incoming, mix_up(stock.stock_up, donor, alpha))


def vector_norm(delta):
    return float(torch.linalg.vector_norm(delta))


def physical_change(stock, outgoing):
    require(stock.shape == outgoing.shape and stock.dtype == outgoing.dtype and stock.device == outgoing.device
            and bool(torch.isfinite(stock).all() and torch.isfinite(outgoing).all()), "Invalid represented residual comparison")
    return outgoing.double() - stock.double()


def bracket_dose(stock, donor, target, *, cap=.5, bisections=40):
    """Locate the first represented displacement at or above target, or use the cap."""
    require(0. < dose(cap) and type(bisections) is int and bisections > 0
            and type(target) in (int, float) and math.isfinite(target) and target > 0., "Invalid dose bracket")
    high = outgoing_at(stock, donor, cap)
    upper = cap, high, vector_norm(physical_change(stock.outgoing, high))
    if upper[2] < target:
        return upper, False
    lower = 0., stock.outgoing, 0.
    for _ in range(bisections):
        midpoint = .5 * (lower[0] + upper[0])
        result = outgoing_at(stock, donor, midpoint)
        length = vector_norm(physical_change(stock.outgoing, result))
        require(lower[2] <= length <= upper[2], "Represented dose lost monotonicity inside the bracket")
        if length < target:
            lower = midpoint, result, length
        else:
            upper = midpoint, result, length
    choose_lower = abs(lower[2] - target) <= abs(upper[2] - target)
    return (lower if choose_lower else upper), True


def match_scope(cells, *, fraction=.5, floor_ratio=.01, cap=.5, bisections=40, norm_tolerance=.05, radial_tolerance=.10):
    """Match two represented edit magnitudes at one caller-defined common target."""
    require(0. < dose(fraction) and 0. < dose(cap) and type(bisections) is int and bisections > 0
            and all(type(x) in (int, float) and math.isfinite(x) and x >= 0.
                                      for x in (floor_ratio, norm_tolerance, radial_tolerance)), "Invalid physical match thresholds")
    cells = tuple(cells)
    require(bool(cells), "The common-dose scope is empty")
    references = []
    for stock, donor, sham in cells:
        full = tuple(vector_norm(physical_change(stock.outgoing, outgoing_at(stock, end, 1.))) for end in (donor, sham))
        references.append(full)
    target = fraction * min(min(pair) for pair in references)
    max_write = max(vector_norm(physical_change(stock.incoming, stock.outgoing)) for stock, _, _ in cells)
    if max_write == 0. or target <= 0. or target < floor_ratio * max_write:
        reason = "zero_stock_write" if max_write == 0. else "zero_full_swap" if target <= 0. else "below_target_floor"
        return {"matched": False, "reason": reason, "target": target, "max_stock_write": max_write,
                "cells": (), "full_norms": tuple(references)}
    audited = []
    for stock, donor, sham in cells:
        chosen = [bracket_dose(stock, end, target, cap=cap, bisections=bisections) for end in (donor, sham)]
        alphas, outgoing, lengths = zip(*(row for row, _ in chosen), strict=True)
        issued = tuple(mix_up(stock.stock_up, end, scale) for end, scale in zip((donor, sham), alphas, strict=True))
        deltas = tuple(physical_change(stock.outgoing, result) for result in outgoing)
        stock_double = stock.outgoing.double()
        r_norm = vector_norm(stock_double)
        radials = tuple(float(torch.dot(stock_double, d)) / (r_norm * n) if r_norm > 0. and n > 0. else None
                        for d, n in zip(deltas, lengths, strict=True))
        radial_gap = abs(radials[0] - radials[1]) if all(value is not None for value in radials) else None
        norms_pass = (all(n > 0. and 1. - norm_tolerance <= n / target <= 1. + norm_tolerance for n in lengths)
                      and abs(lengths[0] - lengths[1]) / target <= norm_tolerance)
        distinct = all(not same_words(stock.outgoing, result) for result in outgoing) and not same_words(*outgoing)
        radial_pass = radial_gap is not None and radial_gap <= radial_tolerance
        matched = norms_pass and radial_pass and distinct
        audited.append({"alphas": alphas, "issued_up": issued, "outgoing": outgoing, "lengths": lengths, "radial_cosines": radials,
                        "radial_gap": radial_gap, "bracket_reached": tuple(reached for _, reached in chosen),
                        "norms_pass": norms_pass, "radial_pass": radial_pass, "pair_and_stock_words_distinct": distinct,
                        "matched": matched})
    complete = all(row["matched"] for row in audited)
    return {"matched": complete, "reason": None if complete else "represented_cell_mismatch",
            "target": target, "max_stock_write": max_write,
            "cells": tuple(audited), "full_norms": tuple(references)}


def verify_issued_pair(stock, planned, actual):
    """Check both live adapter captures against their stock row and physical plan."""
    require(len(actual) == 2, "Expected both live donor and sham adapter observations")
    for write, alpha, issued, predicted in zip(actual, planned["alphas"], planned["issued_up"], planned["outgoing"], strict=True):
        require(isinstance(write, RowWrite) and (write.batch, write.row, write.full_layout, write.alpha) ==
                (stock.batch, stock.row, stock.full_layout, alpha) and same_words(stock.incoming, write.incoming)
                and same_words(stock.stock_up, write.stock_up) and same_words(issued, write.issued_up)
                and same_words(predicted, write.outgoing),
                "The live native edit disagrees with the matched represented plan")
    return planned["matched"]
