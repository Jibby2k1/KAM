"""Observe stock live-token final-query scores without changing the forward pass."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch.utils._python_dispatch import TorchDispatchMode


LAYERS = (7, 15, 23, 31)
HEADS = 4
TOP_K = 4


@dataclass(frozen=True)
class NativeScoreRows:
    """Physical final-query columns, in layer order, with their left-padding mask."""

    scores: torch.Tensor       # FP32 [batch, layers, heads, width]
    legal_keys: torch.Tensor   # bool [batch, width]
    top_indices: torch.Tensor  # int64 [batch, layers, heads, min(4, width)]

    @property
    def width(self):
        return self.scores.size(-1)

    @property
    def left_padding(self):
        return self.width - self.legal_keys.sum(-1)


def _same_words(left, right):
    return (left.shape == right.shape and left.dtype == right.dtype and left.device == right.device
            and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)))


def verify_option_logits(plain, observed):
    """Require bitwise parity for finite, raw A and B logits before grading."""
    if (plain.ndim != 2 or plain.size(-1) != 2 or plain.dtype != torch.float32
            or not torch.isfinite(plain).all() or not _same_words(plain, observed)):
        raise ValueError("observing native scores changed or invalidated the raw option logits")


class _TopFourScores(TorchDispatchMode):
    def __init__(self, legal_keys):
        super().__init__()
        self.legal_keys = legal_keys
        self.top = None
        self.routed = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func == torch.ops.aten.topk.default:
            if self.top is not None:
                raise RuntimeError("one live-token adapter executed more than one native top-k")
            scores = args[0]
            budget = args[1] if len(args) > 1 else kwargs.get("k")
            dimension = args[2] if len(args) > 2 else kwargs.get("dim", -1)
            largest = args[3] if len(args) > 3 else kwargs.get("largest", True)
            ordered = args[4] if len(args) > 4 else kwargs.get("sorted", True)
            batch, width = self.legal_keys.shape
            if (scores.dtype != torch.float32 or scores.shape != (batch, HEADS, width, width)
                    or scores.device != self.legal_keys.device or budget != min(TOP_K, width)
                    or dimension not in (-1, 3) or largest is not True or ordered is not True):
                raise ValueError("unexpected native FP32 top-four score layout or operation")
            result = func(*args, **kwargs)
            values, indices = result
            self.top = tuple(t[..., -1, :].detach().clone() for t in (scores, values, indices))
            return result
        result = func(*args, **kwargs)
        if (func == torch.ops.aten.masked_fill.Scalar and self.top is not None and self.routed is None
                and len(args) == 3 and isinstance(args[2], float) and args[2] == -float("inf")):
            # Native adapter forward masks the complement of its selected keys immediately after top-k.
            batch, width = self.legal_keys.shape
            if result.dtype != torch.float32 or result.shape != (batch, HEADS, width, width):
                raise ValueError("unexpected native post-selection score layout")
            self.routed = result[..., -1, :].detach().clone()
        return result

    def validated(self):
        if self.top is None or self.routed is None:
            raise RuntimeError("native pre-selection scores and the routed score words were not both observed")
        scores, values, indices = self.top
        allowed = self.legal_keys[:, None, :].expand_as(scores)
        if (not torch.equal(torch.isfinite(scores), allowed) or not torch.isneginf(scores[~allowed]).all()
                or not _same_words(values, scores.gather(-1, indices))):
            raise ValueError("native legal support or selected score words differ")
        selected = torch.zeros_like(allowed).scatter_(-1, indices, True) & allowed
        selected_min = scores.masked_fill(~selected, torch.inf).amin(-1)
        excluded_max = scores.masked_fill(~(allowed & ~selected), -torch.inf).amax(-1)
        if (not torch.equal(selected.sum(-1), allowed.sum(-1).clamp_max(indices.size(-1)))
                or not (selected_min >= excluded_max).all()
                or not _same_words(self.routed, scores.masked_fill(~selected, -torch.inf))):
            raise ValueError("native top-four membership or routed score words differ")
        return scores, indices


class NativeScoreCapture:
    """Capture one uncached forward at all four native adapter sites in order."""

    def __init__(self, adapters):
        self.adapters = tuple(adapters)
        if (len(self.adapters) != len(LAYERS) or len(set(self.adapters)) != len(LAYERS)
                or not all(bool(adapter.sparse) for adapter in self.adapters)):
            raise ValueError("expected four distinct native sparse adapters in registered layer order")
        self.last = None
        self.calls = (0,) * len(LAYERS)
        self._active = False
        self._mode = None
        self._current = None
        self._legal = None
        self._rows = []

    def _begin(self, index, adapter, args):
        if self._mode is not None or index != len(self._rows):
            raise RuntimeError("a native adapter was reentered, repeated, or called out of layer order")
        if adapter.cache_enabled or adapter.cache is not None:
            raise ValueError("native score observation requires uncached prefill")
        hidden, = args
        if hidden.ndim != 3 or hidden.shape[:2] != self._legal.shape or hidden.device != self._legal.device:
            raise ValueError("native hidden layout does not match the physical key mask")
        mask = adapter.mask
        if mask is None:
            match = self._legal.all()
        else:
            match = (mask.dtype == torch.bool and mask.device == self._legal.device
                     and torch.equal(mask, self._legal))
        if not match:
            raise ValueError("adapter key mask differs from the declared physical key mask")
        self._mode = _TopFourScores(self._legal)
        self._mode.__enter__()
        self._current = index

    def _end(self, index, _adapter, _args, output):
        if self._current != index:
            return
        mode = self._mode
        self._mode, self._current = None, None
        mode.__exit__(None, None, None)
        if output is not None:
            self._rows.append(mode.validated())

    @contextmanager
    def installed(self, legal_keys):
        """Observe the next forward using its exact bool [batch, width] key mask."""
        if self._active:
            raise RuntimeError("native score observer is already installed")
        self.last = None
        self.calls = (0,) * len(LAYERS)
        if (legal_keys.dtype != torch.bool or legal_keys.ndim != 2 or not all(legal_keys.shape)
                or not legal_keys[:, -1].all() or (legal_keys[:, :-1] & ~legal_keys[:, 1:]).any()):
            raise ValueError("expected nonempty left-padded rows ending in a legal final query")

        self._active = True
        self._legal = legal_keys.detach().clone()
        self._rows = []
        handles = []
        try:
            for index, adapter in enumerate(self.adapters):
                handles.append(adapter.register_forward_pre_hook(
                    lambda module, args, site=index: self._begin(site, module, args), prepend=True))
                handles.append(adapter.register_forward_hook(
                    lambda module, args, output, site=index: self._end(site, module, args, output), always_call=True))
            yield self
            if self._mode is not None or len(self._rows) != len(LAYERS):
                raise RuntimeError("the forward did not observe exactly one native call at every adapter site")
            scores, indices = zip(*self._rows, strict=True)
            self.last = NativeScoreRows(torch.stack(scores, dim=1), self._legal, torch.stack(indices, dim=1))
            self.calls = (1,) * len(LAYERS)
        finally:
            if self._mode is not None:
                self._mode.__exit__(None, None, None)
                self._mode, self._current = None, None
            for handle in reversed(handles):
                handle.remove()
            self._active = False
            self._legal = None
            self._rows = []


def auc_twice_counts(gold, foil):
    """Return exact integer (2*wins + ties, 2*comparisons) for two finite score vectors."""
    if (gold.ndim != 1 or foil.ndim != 1 or not gold.numel() or not foil.numel()
            or gold.dtype != foil.dtype or gold.dtype not in (torch.float32, torch.float64, torch.int64)
            or gold.device != foil.device or not torch.isfinite(gold).all() or not torch.isfinite(foil).all()):
        raise ValueError("rank comparison requires nonempty finite score vectors with a common supported dtype")
    negative = foil.sort().values
    items = gold.contiguous()
    below = torch.searchsorted(negative, items)
    at_or_below = torch.searchsorted(negative, items, right=True)
    return int((below + at_or_below).sum().item()), 2 * gold.numel() * foil.numel()
