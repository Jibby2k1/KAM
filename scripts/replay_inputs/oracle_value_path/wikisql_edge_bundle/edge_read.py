"""Isolate a registered sender group's attention value write before o_proj."""

import torch


def same_words(a, b):
    return (a.shape == b.shape and a.dtype == b.dtype and a.device == b.device
            and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))


def ordered_indices(indices, width):
    if not indices or tuple(sorted(set(indices))) != indices or not 0 <= indices[0] <= indices[-1] < width:
        raise ValueError("positions must be unique, ordered and in bounds")


def source_positions(blocks, foil, question, block_width):
    if not blocks or not foil or set(blocks) & set(foil) or len(set(foil)) != len(foil):
        raise ValueError("evidence and background need disjoint registered blocks")

    def span(block):
        return range(max(1, block * block_width), min(question, (block + 1) * block_width))

    evidence = tuple(sorted(position for block in set(blocks) for position in span(block)))
    pool = [position for block in foil for position in span(block)]
    background = tuple(sorted(pool[:len(evidence)]))
    ordered_indices(evidence, question)
    ordered_indices(background, question)
    if len(evidence) != len(background):
        raise ValueError("registered background cannot match the source token count")
    return evidence, background


def zero_senders(values, senders):
    """Keep the native layout, K/Q and the value words outside the sender."""
    if values.ndim != 4 or values.stride(-1) != 1:
        raise ValueError("expected the native batch-head-token-coordinate value layout")
    ordered_indices(senders, values.shape[-2])
    edited = values.clone(memory_format=torch.preserve_format)
    if edited.stride() != values.stride():
        raise ValueError("zeroed value replay would change native strides")
    edited.index_fill_(-2, torch.tensor(senders, device=values.device), 0)
    return edited


def receiver_edit(base, base_zero, start, *, flash=None, flash_zero=None):
    """Return only the edited suffix in the native output layout [B,T,H,D]."""
    if base.ndim != 4 or not 0 < start < base.shape[1]:
        raise ValueError("expected nonempty registered receiver suffix and native attention output")
    replay = (base_zero,) if flash is None and flash_zero is None else (base_zero, flash, flash_zero)
    if any(x is None or x.shape != base.shape or x.dtype != base.dtype or x.device != base.device for x in replay):
        raise ValueError("native reads differ in shape, dtype or device")
    if len(replay) == 1:
        return base_zero[:, start:]
    # The operands already have native BF16 rounding. Lift those represented
    # values for subtraction and sum, and apply just one receiver-side cast.
    return (base_zero[:, start:].float() + (flash[:, start:].float() - flash_zero[:, start:].float())).to(base.dtype)


def splice(base, edited_suffix, start):
    if (not 0 < start < base.shape[1] or base[:, start:].shape != edited_suffix.shape
            or base.dtype != edited_suffix.dtype or base.device != edited_suffix.device):
        raise ValueError("invalid registered attention splice")
    edited = base.clone(memory_format=torch.preserve_format)
    edited[:, start:].copy_(edited_suffix)
    if not same_words(base[:, :start], edited[:, :start]):
        raise RuntimeError("an unregistered attention row changed")
    return edited
