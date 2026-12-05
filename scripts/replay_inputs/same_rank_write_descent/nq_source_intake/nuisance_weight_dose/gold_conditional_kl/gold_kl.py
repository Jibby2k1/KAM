"""Exact gold-event and conditional alternative components of forward KL."""

from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F


# Declared numerical parity against the archived FP64 reduction and the chain law.
ABSOLUTE, RELATIVE = 1e-12, 1e-10


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def tolerance(a, b):
    return ABSOLUTE + RELATIVE * max(abs(float(a)), abs(float(b)))


@dataclass(frozen=True, repr=False)
class TokenComponents:
    total: torch.Tensor
    gold_event: torch.Tensor
    weighted_other: torch.Tensor
    conditional_other: torch.Tensor
    stock_other_mass: torch.Tensor

    def means(self):
        return {"total_kl": float(self.total.mean()), "gold_event_kl": float(self.gold_event.mean()),
                "weighted_other_kl": float(self.weighted_other.mean()),
                "conditional_other_kl": float(self.conditional_other.mean()),
                "max_token_closure_error": float((self.total - self.gold_event - self.weighted_other).abs().max())}


def stable_kl_rows(log_p, log_q):
    """Use the nonnegative convex residual, with a safe equivalent far from zero."""
    delta = log_q - log_p
    p = log_p.exp()
    near = delta.abs() <= 0.5
    near_delta = torch.where(near, delta, 0.)
    terms = torch.where(near, p * (near_delta.expm1() - near_delta),
                        log_q.exp() - p * (1. + delta))
    return terms.sum(dim=-1)


def _validate(stock, edited, target):
    require(isinstance(stock, torch.Tensor) and isinstance(edited, torch.Tensor)
            and isinstance(target, torch.Tensor) and stock.ndim == edited.ndim == 2
            and stock.shape == edited.shape and stock.shape[0] >= 1 and stock.shape[1] >= 2
            and stock.dtype == edited.dtype and stock.dtype in (torch.bfloat16, torch.float64)
            and target.dtype == torch.long and target.shape == (stock.shape[0],)
            and stock.device == edited.device == target.device
            and bool(((target >= 0) & (target < stock.shape[1])).all())
            and bool(torch.isfinite(stock).all()) and bool(torch.isfinite(edited).all()),
            "finite paired native token logits and one legal supplied gold token per row required")


@torch.no_grad()
def split_forward_kl(stock, edited, target):
    """Return the original forward KL and its exact two-component chain decomposition."""
    _validate(stock, edited, target)
    positions = torch.arange(stock.shape[-1], device=stock.device)
    alternative = positions != target[:, None]
    distributions = []
    for logits in (stock.double(), edited.double()):
        other_logits = logits.masked_select(alternative).reshape(len(target), -1)
        gold_logits = logits.gather(-1, target[:, None])
        two_events = torch.cat((gold_logits, torch.logsumexp(other_logits, -1)[:, None]), -1)
        distributions.append((F.log_softmax(logits, -1),
                              F.log_softmax(two_events, -1), F.log_softmax(other_logits, -1)))
    (full_stock, event_stock, below_stock), (full_edited, event_edited, below_edited) = distributions
    total = stable_kl_rows(full_stock, full_edited)
    gold = stable_kl_rows(event_stock, event_edited)
    conditional = stable_kl_rows(below_stock, below_edited)
    stock_other_mass = event_stock[:, 1].exp()
    weighted = stock_other_mass * conditional
    expanded = gold + weighted
    residual = (total - expanded).abs()
    margin = ABSOLUTE + RELATIVE * torch.maximum(total.abs(), expanded.abs())
    require(all(bool(torch.isfinite(value).all() & (value >= 0.).all())
                for value in (total, gold, conditional, weighted))
            and bool((residual <= margin).all()),
            "the finite nonnegative KL chain decomposition did not close per token")
    return TokenComponents(total, gold, weighted, conditional, stock_other_mass)


def validate_scalar_decomposition(record):
    """Audit only the sealed secondary scalar means and closure diagnostics."""
    names = {"total_kl","gold_event_kl","weighted_other_kl","conditional_other_kl","max_token_closure_error",
             "old_kl_absolute_error"}
    require(type(record) is dict and record.keys() == names
            and all(type(value) is float and math.isfinite(value) and value >= 0. for value in record.values()),
            "one signed edit lacks finite nonnegative KL component scalars")
    total=record["total_kl"]
    components=record["gold_event_kl"]+record["weighted_other_kl"]
    require(abs(total-components) <= tolerance(total,components)
            and record["weighted_other_kl"] <= record["conditional_other_kl"] + tolerance(
                record["weighted_other_kl"],record["conditional_other_kl"]),
            "aggregate native KL chain does not close")
