"""Fixed-support FP32 read crossover and evidence-mass restoration."""

from dataclasses import dataclass
from enum import IntEnum

import torch

from even_intervention import same_words


@dataclass(frozen=True)
class RoutedRead:
    weights: torch.Tensor
    value: torch.Tensor


@dataclass(frozen=True)
class Crossover:
    stock: RoutedRead
    odd: RoutedRead
    odd_on_stock: RoutedRead
    stock_on_odd: RoutedRead
    stable: torch.Tensor
    total: torch.Tensor
    weight_on_stock: torch.Tensor
    membership_under_odd: torch.Tensor
    membership_under_stock: torch.Tensor
    weight_on_odd: torch.Tensor


class MassStatus(IntEnum):
    EMPTY_SUPPORT = 0
    GROUP_ABSENT = 1
    COMPLEMENT_ABSENT = 2
    DEGENERATE_MASS = 3
    TARGET_OUTSIDE_TOTAL = 4
    ZERO_DOSE = 5
    ROUNDED_UNCHANGED = 6
    UNREPRESENTABLE_SUPPORT = 7
    APPLIED = 8


@dataclass(frozen=True)
class MassRestore:
    read: RoutedRead
    status: torch.Tensor
    target_group_mass: torch.Tensor
    edited_group_mass: torch.Tensor
    issued_group_mass: torch.Tensor
    edited_total_mass: torch.Tensor
    issued_total_mass: torch.Tensor
    ideal_group_mass_delta: torch.Tensor
    conditional_value_contrast: torch.Tensor
    ideal_read_delta: torch.Tensor
    represented_read_delta: torch.Tensor
    read_roundoff: torch.Tensor


def _head_bank(weights, values):
    if weights.ndim != 3 or not weights.numel() or weights.dtype != torch.float32:
        raise ValueError("read weights must be nonempty batch-by-head-by-key FP32 rows")
    batch, heads, keys = weights.shape
    if (values.ndim != 3 or values.shape[:2] != (batch, keys) or not values.size(-1)
            or values.size(-1) % heads or values.dtype not in (torch.bfloat16, torch.float32)
            or values.device != weights.device or not torch.isfinite(values).all()):
        raise ValueError("the value bank does not match the represented query/head geometry")
    return values.unflatten(-1, (heads, values.size(-1) // heads)).transpose(1, 2)


def fp32_value_read(weights, values):
    """Replay the full key-axis FP32 product for a single observed query.

    Keeping the original key ordering avoids dependence on a gathered
    shortlist's reduction order. A native caller can provide a full-prefill
    writer to reproduce its exact GEMM shape and separately confirm word parity.
    """
    bank = _head_bank(weights, values)
    with torch.autocast(weights.device.type, enabled=False):
        return (weights.unsqueeze(-2) @ bank.float()).squeeze(-2)


def _make_read(weights, values, value_read):
    read = value_read(weights, values)
    expected = (*weights.shape[:2], values.size(-1) // weights.size(1))
    if (read.shape != expected or read.dtype != torch.float32 or read.device != weights.device
            or not torch.isfinite(read).all()):
        raise ValueError("the read writer did not return exact-shape, finite FP32 value words")
    return RoutedRead(weights, read)


def _check_observed(read):
    scores, allowed, selected = read.scores, read.allowed, read.selected
    if (scores.ndim != 3 or not scores.numel() or scores.dtype != torch.float32
            or any(mask.dtype != torch.bool or mask.shape != scores.shape or mask.device != scores.device
                   for mask in (allowed, selected))):
        raise ValueError("observed routes require aligned FP32 scores and Boolean masks")
    if (not torch.equal(torch.isfinite(scores), allowed) or not torch.isneginf(scores[~allowed]).all()
            or (selected & ~allowed).any()
            or not torch.equal(selected.sum(-1), allowed.sum(-1).clamp_max(4))):
        raise ValueError("observed scores do not match the legal top-four inventory")
    selected_min = scores.masked_fill(~selected, torch.inf).amin(-1)
    outside_max = scores.masked_fill(~(allowed & ~selected), -torch.inf).amax(-1)
    if not (selected_min >= outside_max).all():
        raise ValueError("observed native route is not a top-four support")
    _head_bank(scores, read.values)


def routed_weights(scores, allowed, selected):
    """Mirror the original native mask, FP32 softmax and empty-row sequence."""
    permitted = allowed & selected
    with torch.autocast(scores.device.type, enabled=False):
        routed = scores.masked_fill(~permitted, -torch.inf).masked_fill(~allowed.any(-1, keepdim=True), 0.)
        return routed.softmax(-1).masked_fill(~permitted, 0.)


def crossover(stock, odd, *, value_read=fp32_value_read) -> Crossover:
    """Cross native FP32 score rows with either observed top-four support."""
    for observed in (stock, odd):
        _check_observed(observed)
    if (not same_words(stock.allowed, odd.allowed) or not same_words(stock.keys, odd.keys)
            or not same_words(stock.values, odd.values)):
        raise ValueError("fixed-support crossover requires exact legal keys and values in both modes")

    def read_with(scores, selected):
        return _make_read(routed_weights(scores, stock.allowed, selected), stock.values, value_read)

    ss = read_with(stock.scores, stock.selected)
    oo = read_with(odd.scores, odd.selected)
    os = read_with(odd.scores, stock.selected)
    so = read_with(stock.scores, odd.selected)
    stable = (stock.selected == odd.selected).all(-1)
    for native, crossed in ((ss, so), (oo, os)):
        if (not same_words(native.weights[stable], crossed.weights[stable])
                or not same_words(native.value[stable], crossed.value[stable])):
            raise ValueError("stable support failed exact collapse under a membership-only replacement")

    ss_words, oo_words, os_words, so_words = (read.value.double() for read in (ss, oo, os, so))
    # Subtract represented FP32 endpoints in FP64. Retain both telescoping
    # paths because the order matters on a changed support.
    return Crossover(ss, oo, os, so, stable, oo_words - ss_words, os_words - ss_words,
                     oo_words - os_words, so_words - ss_words, oo_words - so_words)


def _fixed_weights(read, selected, values, value_read):
    weights = read.weights
    _head_bank(weights, values)
    if (weights.shape != selected.shape or weights.device != selected.device
            or not torch.isfinite(weights).all() or (weights < 0).any() or (weights[~selected] != 0.).any()):
        raise ValueError("probability words do not respect the fixed native support")
    total = weights.double().sum(-1)
    if ((total - selected.any(-1).double()).abs() > 4 * torch.finfo(torch.float32).eps).any():
        raise ValueError("probability words do not have native softmax mass")
    represented = _make_read(weights, values, value_read)
    if not same_words(read.value, represented.value):
        raise ValueError("reference read does not reproduce for the same value bank")
    return weights.double()


def restore_group_mass(stock_on_fixed, edited_on_fixed, selected, group, values, *,
                       value_read=fp32_value_read) -> MassRestore:
    """Restore the stock group's mass while preserving edited conditionals.

    The ideal calculation preserves the edited row's represented total and
    assigns the group's represented stock mass exactly before issuance. FP32
    casting and the native product can introduce residual roundoff. A tiny
    native softmax total can differ from one, so forcing one here would edit
    both the allocation and the complete row's scale. Unavailable groups
    keep the exact edited read, with a separate status for each reason.
    """
    if (selected.dtype != torch.bool or group.dtype != torch.bool or group.shape != selected.shape
            or group.device != selected.device or (selected.sum(-1) > 4).any()):
        raise ValueError("mass restoration requires one exact group mask on a fixed top-four support")
    p = _fixed_weights(stock_on_fixed, selected, values, value_read)
    q = _fixed_weights(edited_on_fixed, selected, values, value_read)
    inside, outside = selected & group, selected & ~group
    p_inside, p_outside = (p.masked_fill(~mask, 0.).sum(-1) for mask in (inside, outside))
    q_inside, q_outside = (q.masked_fill(~mask, 0.).sum(-1) for mask in (inside, outside))
    q_total = q.sum(-1)
    has_inside, has_outside = inside.any(-1), outside.any(-1)
    mixed = has_inside & has_outside
    positive = (p_inside > 0.) & (p_outside > 0.) & (q_inside > 0.) & (q_outside > 0.)
    feasible = mixed & positive & (p_inside < q_total)
    mass_delta = p_inside - q_inside
    requested = feasible & (mass_delta != 0.)

    conditional_inside = q.masked_fill(~inside, 0.) / torch.where(q_inside > 0., q_inside, 1.).unsqueeze(-1)
    conditional_outside = q.masked_fill(~outside, 0.) / torch.where(q_outside > 0., q_outside, 1.).unsqueeze(-1)
    adjusted = (p_inside.unsqueeze(-1) * conditional_inside
                + (q_total - p_inside).unsqueeze(-1) * conditional_outside).float()
    changed_probability_support = ((adjusted > 0.) != (edited_on_fixed.weights > 0.)).any(-1)
    issue = requested & ~changed_probability_support
    weights = torch.where(issue.unsqueeze(-1), adjusted, edited_on_fixed.weights)
    issued_words = weights.contiguous().view(torch.int32)
    edited_words = edited_on_fixed.weights.contiguous().view(torch.int32)
    changed_words = (issued_words != edited_words).any(-1)
    actual = _make_read(weights, values, value_read)
    if not same_words(actual.value[~changed_words], edited_on_fixed.value[~changed_words]):
        raise ValueError("a nonissued mass restoration changed the represented reference read")

    status = torch.full_like(q_total, MassStatus.EMPTY_SUPPORT, dtype=torch.int64)
    status[~has_inside & has_outside] = MassStatus.GROUP_ABSENT
    status[has_inside & ~has_outside] = MassStatus.COMPLEMENT_ABSENT
    status[mixed & ~positive] = MassStatus.DEGENERATE_MASS
    status[mixed & positive & ~feasible] = MassStatus.TARGET_OUTSIDE_TOTAL
    status[feasible & ~requested] = MassStatus.ZERO_DOSE
    status[requested & changed_probability_support] = MassStatus.UNREPRESENTABLE_SUPPORT
    status[issue & ~changed_words] = MassStatus.ROUNDED_UNCHANGED
    status[issue & changed_words] = MassStatus.APPLIED

    bank = _head_bank(edited_on_fixed.weights, values).double()
    contrast = ((conditional_inside - conditional_outside).unsqueeze(-1) * bank).sum(-2)
    contrast = torch.where(feasible.unsqueeze(-1), contrast, 0.)
    ideal_mass_delta = torch.where(issue, mass_delta, 0.)
    ideal_delta = ideal_mass_delta.unsqueeze(-1) * contrast
    represented_delta = actual.value.double() - edited_on_fixed.value.double()
    issued = weights.double()
    return MassRestore(actual, status, p_inside, q_inside, issued.masked_fill(~inside, 0.).sum(-1), q_total,
                       issued.sum(-1), ideal_mass_delta, contrast, ideal_delta, represented_delta,
                       represented_delta - ideal_delta)
