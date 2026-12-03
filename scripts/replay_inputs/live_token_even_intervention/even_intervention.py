"""One-site, native-path SiLU even-component interventions."""

from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F


MODES = ("stock", "odd", "amplify")


def same_words(left, right):
    return (left.shape == right.shape and left.dtype == right.dtype and left.device == right.device
            and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)))


def dose(issued, stock, odd):
    """Compare represented removal and issued edit at one common boundary."""
    reference = stock.double() - odd.double()
    delta = issued.double() - stock.double()
    reference_norm = float(torch.linalg.vector_norm(reference))
    actual_norm = float(torch.linalg.vector_norm(delta))
    inner = float((delta * reference).sum())
    return {
        "elements": delta.numel(), "inner_product": inner,
        "stock_to_odd_l2": reference_norm, "issued_from_stock_l2": actual_norm,
        "stock_to_odd_rms": reference_norm / reference.numel()**.5,
        "issued_from_stock_rms": actual_norm / delta.numel()**.5,
        "relative_l2": actual_norm / reference_norm if reference_norm else None,
        "cosine_to_even_direction": max(-1., min(1., inner / (actual_norm * reference_norm)))
        if actual_norm and reference_norm else None,
    }


class EvenIntervention:
    """Edit only one live-token SiLU query branch, preserving its native reader.

    The adapter and all weights stay fixed. Stock passes the original argument
    and return values through unchanged. Odd feeds a/2 to the original
    query_out. Amplify feeds the reflected activation 2*SiLU(a)-a/2, rounded
    once to its original dtype. Query diagnostics use the native output map
    and the native addition to the captured base Q for the current recipient.
    """

    def __init__(self, adapter, mode="stock", *, query_rows=None, audit=True, on_audit=None):
        if mode not in MODES:
            raise ValueError(f"unknown intervention mode: {mode}")
        if any(not isinstance(getattr(adapter, name, None), nn.Linear)
               for name in ("query_in", "query_out", "qkv")):
            raise ValueError("this intervention requires the native live-token linear modules")
        qin, qout, qkv = adapter.query_in, adapter.query_out, adapter.qkv
        if (qin.bias is not None or qout.bias is not None
                or qin.out_features != qout.in_features or qout.out_features * 3 != qkv.out_features
                or qin.in_features != qkv.in_features or not bool(getattr(adapter, "silu", False))):
            raise ValueError("a bias-free, enabled SiLU query residual is required")
        if query_rows is not None:
            query_rows = tuple(query_rows)
            if not query_rows or any(type(row) is not int for row in query_rows):
                raise ValueError("query_rows must be a nonempty integer collection")
        if on_audit is not None and (not audit or not callable(on_audit)):
            raise ValueError("on_audit requires enabled audits and a callable")
        self.adapter, self.mode, self.query_rows, self.audit = adapter, mode, query_rows, audit
        self.on_audit = on_audit
        self.active = False
        self.calls = 0
        self.last_audit = None
        self.frame = {}

    def _query_base(self, _module, _args, output):
        if "base" in self.frame or "preactivation" in self.frame:
            raise RuntimeError("the native Q/K/V projection repeated before the query edit")
        self.frame["base"] = output.chunk(3, dim=-1)[0]

    def _preactivation(self, _module, _args, output):
        if "preactivation" in self.frame or (self.audit and "base" not in self.frame):
            raise RuntimeError("the SiLU projections did not run in their native order")
        self.frame["preactivation"] = output

    def _query_rows(self, stock):
        if self.query_rows is None:
            return None
        width = stock.size(-2)
        positions = sorted(row if row >= 0 else width + row for row in self.query_rows)
        if positions[0] < 0 or positions[-1] >= width or len(set(positions)) != len(positions):
            raise ValueError("query rows must address distinct positions in the current token layout")
        return torch.tensor(positions, device=stock.device, dtype=torch.long)

    def _edit(self, _module, args):
        if len(args) != 1 or "preactivation" not in self.frame or "stock_activation" in self.frame:
            raise RuntimeError("unexpected invocation of the native query_out")
        stock = args[0]
        a = self.frame.pop("preactivation")
        if (a.shape != stock.shape or a.dtype != stock.dtype or a.device != stock.device
                or a.ndim != 3 or not a.is_floating_point()):
            raise ValueError("native SiLU activation no longer matches the projected input")
        if self.mode == "stock" and not self.audit:
            return None
        odd = a * 0.5
        rows = self._query_rows(stock)
        self.frame.update({"stock_activation": stock, "odd_activation": odd, "rows": rows})
        if self.mode == "stock":
            self.frame["issued_activation"] = stock
            return None
        if self.mode == "odd":
            patch = odd
        else:
            arithmetic = torch.float64 if stock.dtype == torch.float64 else torch.float32
            patch = (2 * stock.to(arithmetic) - odd.to(arithmetic)).to(stock.dtype)
        if rows is not None:
            patch = stock.index_copy(-2, rows, patch.index_select(-2, rows))
        self.frame["issued_activation"] = patch
        return (patch,)

    def _observe(self, module, _args, output):
        if not self.audit:
            self.frame.clear()
            self.calls += 1
            return
        if set(self.frame) != {"base", "stock_activation", "odd_activation", "issued_activation", "rows"}:
            raise RuntimeError("the native query residual did not reach its output once")
        base = self.frame["base"]
        stock, odd, issued = (self.frame[key] for key in ("stock_activation", "odd_activation", "issued_activation"))
        rows = self.frame["rows"]

        def take(tensor):
            return tensor if rows is None else tensor.index_select(-2, rows)

        # The counterfactual projections preserve the native operand shape and
        # current autocast context rather than projecting a shrunk row batch.
        stock_out = output if self.mode == "stock" else F.linear(stock, module.weight)
        odd_out = output if self.mode == "odd" and rows is None else F.linear(odd, module.weight)
        if output.shape != base.shape or any(x.dtype != output.dtype for x in (base, stock_out, odd_out)):
            raise ValueError("unexpected native query residual shape or cast")
        if not all(bool(torch.isfinite(value).all()) for value in (issued, output, stock_out, odd_out, base)):
            raise ValueError("nonfinite live-token query intervention")

        query, stock_query, odd_query = base + output, base + stock_out, base + odd_out
        if not bool(torch.isfinite(query).all()):
            raise ValueError("nonfinite issued native query")
        outside_rows_exact = True
        if rows is not None:
            unrelated = torch.ones(stock.size(-2), device=stock.device, dtype=torch.bool)
            unrelated[rows] = False
            outside_rows_exact = same_words(stock[..., unrelated, :], issued[..., unrelated, :])
            if not outside_rows_exact:
                raise AssertionError("the intervention modified an unrelated activation row")

        self.last_audit = {
            "mode": self.mode,
            "query_rows_per_presentation": stock.size(-2) if rows is None else rows.numel(),
            "batch_size": stock.size(0), "unselected_activation_words_exact": outside_rows_exact,
            "activation": dose(take(issued), take(stock), take(odd)),
            "projected_branch": dose(take(output), take(stock_out), take(odd_out)),
            "query": dose(take(query), take(stock_query), take(odd_query)),
        }
        self.frame.clear()
        self.calls += 1
        if self.on_audit is not None:
            self.on_audit(self.last_audit)

    @contextmanager
    def installed(self):
        if self.active:
            raise RuntimeError("a live-token query intervention is already installed")
        self.active = True
        self.calls, self.last_audit = 0, None
        handles = []
        try:
            if self.audit:
                handles.append(self.adapter.qkv.register_forward_hook(self._query_base))
            handles.append(self.adapter.query_in.register_forward_hook(self._preactivation))
            handles.append(self.adapter.query_out.register_forward_pre_hook(self._edit))
            handles.append(self.adapter.query_out.register_forward_hook(self._observe))
            yield self
            if self.frame:
                raise RuntimeError("an incomplete live-token query intervention was observed")
        finally:
            for handle in reversed(handles):
                handle.remove()
            self.frame.clear()
            self.active = False
