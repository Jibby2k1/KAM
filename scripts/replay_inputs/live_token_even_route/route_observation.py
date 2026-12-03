"""Observe an adapter's actual FP32 score operands and exact top-four read."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from even_intervention import same_words


@dataclass
class NativeRead:
    scores: torch.Tensor
    allowed: torch.Tensor
    selected: torch.Tensor
    query: torch.Tensor
    keys: torch.Tensor
    values: torch.Tensor


class _ReadOps(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.topk = None
        self.routed = None
        self.query = None
        self.key_operand = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        if func in (torch.ops.aten.matmul.default, torch.ops.aten.bmm.default) and self.topk is None:
            left, right = args
            if (self.query is not None or left.dtype != torch.float32 or right.dtype != torch.float32
                    or left.ndim not in (3, 4) or right.ndim != left.ndim):
                raise ValueError("the native score product changed order or operand precision")
            self.query = left[..., -1, :].clone()
            self.key_operand = right
        elif func is torch.ops.aten.topk.default:
            if self.topk is not None:
                raise RuntimeError("multiple native top-k operations in the instrumented adapter")
            scores = args[0]
            k, dimension = args[1], args[2] if len(args) > 2 else kwargs.get("dim", -1)
            if (scores.dtype != torch.float32 or scores.ndim != 4 or scores.size(-2) != scores.size(-1)
                    or dimension not in (-1, 3) or k != min(4, scores.size(-1))):
                raise ValueError("native top-four score layout, precision or budget changed")
            values, indices = result
            # Export only the final query from the native operator. The clone
            # also avoids retaining the original quadratic score buffer.
            self.topk = tuple(item[..., -1, :].clone() for item in (scores, values, indices))
        elif (func is torch.ops.aten.masked_fill.Scalar and self.topk is not None and self.routed is None
              and isinstance(args[2], float) and args[2] == -float("inf")):
            # This is the first routed -inf mask downstream of the observed
            # top-k. Later masks handle empty rows and post-softmax weights.
            self.routed = result[..., -1, :].clone()
        return result

    def validated(self, key_mask, keys, values):
        if self.topk is None or self.routed is None or self.query is None:
            raise RuntimeError("did not observe native top-four scoring and subsequent route mask")
        scores, top_values, indices = self.topk
        batch, heads, keys_count = scores.shape
        dot_keys = keys.unflatten(-1, (heads, self.query.shape[-1])).permute(0, 2, 3, 1)
        if not same_words(self.key_operand, dot_keys.reshape_as(self.key_operand).float()):
            raise ValueError("native QK product no longer uses the observed key words")
        if key_mask is None:
            key_mask = torch.ones((batch, keys_count), dtype=torch.bool, device=scores.device)
        if key_mask.dtype != torch.bool or key_mask.shape != (batch, keys_count):
            raise ValueError("native legal-key mask changed shape or precision")
        allowed = key_mask[:, None, :].expand_as(scores)
        if not (torch.equal(torch.isfinite(scores), allowed) and torch.isneginf(scores[~allowed]).all()
                and same_words(top_values, scores.gather(-1, indices))):
            raise ValueError("native pre-top-k finite support or selected score words differ")
        selected = torch.zeros_like(allowed).scatter_(-1, indices, True) & allowed
        if not torch.equal(selected.sum(-1), allowed.sum(-1).clamp_max(indices.size(-1))):
            raise ValueError("native selected support differs from the legal top-four budget")
        expected = scores.masked_fill(~selected, -torch.inf)
        if not same_words(self.routed, expected):
            raise ValueError("post-top-k routed score words differ from the legal shortlist")
        chosen_min = scores.masked_fill(~selected, torch.inf).amin(-1)
        outside_max = scores.masked_fill(~(allowed & ~selected), -torch.inf).amax(-1)
        if not torch.all(chosen_min >= outside_max):
            raise ValueError("a legally selected key scored below an eligible unselected key")
        return NativeRead(scores, allowed, selected, self.query.reshape(batch, heads, -1), keys, values)


class ObserveNativeRead:
    """Scope dispatch to one adapter, retaining only final-query route data."""

    def __init__(self, adapter):
        if not bool(adapter.sparse):
            raise ValueError("this observation requires the archived sparse adapter")
        self.adapter = adapter
        self.active = False
        self.ops = None
        self.kv = None
        self.last = None
        self.calls = 0

    def _begin(self, _module, _args):
        if self.ops is not None or self.kv is not None or self.adapter.cache_enabled or self.adapter.cache is not None:
            raise RuntimeError("reentrant or cached native read")
        self.ops = _ReadOps()
        self.ops.__enter__()

    def _kv(self, _module, _args, output):
        if self.kv is not None:
            raise RuntimeError("the native Q/K/V projection repeated")
        _, key, value = output.chunk(3, dim=-1)
        self.kv = key.detach(), value.detach()

    def _end(self, _module, _args, output):
        if self.ops is None:
            return
        ops, kv = self.ops, self.kv
        self.ops = self.kv = None
        ops.__exit__(None, None, None)
        if output is not None:
            if kv is None:
                raise RuntimeError("the native read did not reach its Q/K/V projection")
            self.last = ops.validated(self.adapter.mask, *kv)
            self.calls += 1

    @contextmanager
    def installed(self):
        if self.active:
            raise RuntimeError("native read observer is already installed")
        self.active = True
        self.last, self.calls = None, 0
        handles = []
        try:
            handles.append(self.adapter.register_forward_pre_hook(self._begin, prepend=True))
            handles.append(self.adapter.qkv.register_forward_hook(self._kv))
            handles.append(self.adapter.register_forward_hook(self._end, always_call=True))
            yield self
        finally:
            if self.ops is not None:
                self.ops.__exit__(None, None, None)
                self.ops = self.kv = None
            for handle in reversed(handles):
                handle.remove()
            self.active = False


def final_route_statistics(stock, odd, amplify):
    """Summarize all and only legally scoreable keys, independently by head.

    Score values are native FP32 words. Subtraction and reduction promote
    those represented values to FP64, without recomputing any native dot.
    A row-wide shift does not affect selection, so both raw and centered
    score doses are retained. Invalid places are zeroed before subtraction.
    """
    for edit in (odd, amplify):
        if (not torch.equal(stock.allowed, edit.allowed)
                or not same_words(stock.keys, edit.keys) or not same_words(stock.values, edit.values)):
            raise ValueError("support or native K/V words changed during a query-only edit")

    legal = stock.allowed
    counts = legal.sum(-1)
    slots = stock.selected.sum(-1)
    nontrivial = counts > slots
    score = stock.scores.double()
    positive_infinity = score.new_tensor(torch.inf)
    negative_infinity = score.new_tensor(-torch.inf)
    stock_outside = legal & ~stock.selected
    gap = (score.masked_fill(~stock.selected, torch.inf).amin(-1)
           - score.masked_fill(~stock_outside, -torch.inf).amax(-1))
    gap_lower = torch.nextafter(gap, negative_infinity)
    gap = gap.masked_fill(~nontrivial, 0.)

    def motion(edit):
        safe = lambda read: read.scores.double().masked_fill(~legal, 0.)
        difference = safe(edit) - safe(stock)
        centered = (difference - difference.sum(-1, keepdim=True) / counts.clamp_min(1)[..., None])
        centered = centered.masked_fill(~legal, 0.)
        return difference, centered

    delta_odd, centered_odd = motion(odd)
    delta_amp, centered_amp = motion(amplify)
    query_odd = odd.query.double() - stock.query.double()
    query_amp = amplify.query.double() - stock.query.double()
    if not all(torch.isfinite(item).all() for item in (stock.query, query_odd, query_amp)):
        raise ValueError("nonfinite native final-query operands")
    out = {"rows": torch.ones_like(counts), "valid_keys": counts, "selected_slots": slots,
           "contestable_rows": nontrivial, "stock_tied_boundary_rows": nontrivial & (gap == 0),
           "stock_gap_sum": gap, "centered_odd_amplify_inner": (centered_odd * centered_amp).sum(-1),
           "query_coordinates": torch.full_like(counts, stock.query.shape[-1]),
           "query_odd_amplify_inner": (query_odd * query_amp).sum(-1),
           "odd_query_delta_sq": query_odd.square().sum(-1),
           "amplify_query_delta_sq": query_amp.square().sum(-1)}
    for name, edit, delta, centered in (("odd", odd, delta_odd, centered_odd),
                                       ("amplify", amplify, delta_amp, centered_amp)):
        overlap = (stock.selected & edit.selected).sum(-1)
        changes = slots - overlap
        oscillation = delta.masked_fill(~legal, -torch.inf).amax(-1) - delta.masked_fill(~legal, torch.inf).amin(-1)
        oscillation = oscillation.masked_fill(counts == 0, 0.)
        # Round each bound outward around the exact real values of captured
        # FP32 words. Even on a tied cutoff these tests can only certify a
        # strict margin, regardless of device top-k tie-breaking.
        delta_upper = torch.nextafter(delta, positive_infinity)
        delta_lower = torch.nextafter(delta, negative_infinity)
        swing = (delta_upper.masked_fill(~legal, -torch.inf).amax(-1)
                 - delta_lower.masked_fill(~legal, torch.inf).amin(-1))
        guaranteed = nontrivial & (gap_lower > torch.nextafter(swing, positive_infinity))
        if torch.any(guaranteed & (changes != 0)):
            raise AssertionError("the observed native route contradicts the captured-score gap test")
        delta_inside = delta_lower.masked_fill(~stock.selected, torch.inf).amin(-1)
        delta_outside = delta_upper.masked_fill(~stock_outside, -torch.inf).amax(-1)
        directional = nontrivial & (gap_lower > torch.nextafter(delta_outside - delta_inside, positive_infinity))
        if torch.any(directional & (changes != 0)):
            raise AssertionError("the native route contradicts the signed captured-score gap test")
        out.update({f"{name}_{key}": value for key, value in {
            "replaced_slots": changes, "changed_rows": changes > 0,
            "raw_delta_sq": delta.square().sum(-1), "centered_delta_sq": centered.square().sum(-1),
            "oscillation_sum": oscillation, "zero_score_delta_rows": delta.abs().amax(-1) == 0,
            "gap_stable_rows": guaranteed, "directional_gap_stable_rows": directional,
        }.items()})
    out["opposite_edits_selected_slot_disagreement"] = slots - (odd.selected & amplify.selected).sum(-1)
    out["opposite_edits_rows_disagree"] = out["opposite_edits_selected_slot_disagreement"] > 0
    return out
