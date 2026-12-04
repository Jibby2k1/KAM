"""Exact position-bank splices at either of two frozen native output cuts."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn

from up_exchange import copy_layout, exact_layout, same_words

CUTS = ("embedding", "post_block16")
HOSTS = ("removed", "sham")
SETS = ("W", "C", "union")


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class SourcePositions:
    witness: tuple
    control: tuple
    before: int

    def __post_init__(self):
        require(type(self.before) is int and self.before > 0, "invalid pre-receiver source boundary")
        for positions in (self.witness, self.control):
            require(type(positions) is tuple and bool(positions)
                    and all(type(p) is int and 0 <= p < self.before for p in positions)
                    and tuple(sorted(set(positions))) == positions, "a registered source group is invalid")
        require(not set(self.witness).intersection(self.control), "registered source groups overlap")

    @property
    def union(self):
        return tuple(sorted(self.witness + self.control))

    def within(self, group):
        positions = {"W": self.witness, "C": self.control, "union": self.union}[group]
        lookup = {p: i for i, p in enumerate(self.union)}
        return positions, tuple(lookup[p] for p in positions)


@dataclass(frozen=True)
class Bank:
    layout: tuple
    rows: torch.Tensor
    full_embedding: torch.Tensor | None


def select_rows(tensor, positions):
    index = torch.tensor(positions, device=tensor.device, dtype=torch.long)
    return tensor.index_select(1, index)


def contiguous_runs(positions):
    start = last = positions[0]
    for position in positions[1:]:
        if position != last + 1:
            yield start, last + 1
            start = position
        last = position
    yield start, last + 1


def same_outside(left, right, positions):
    start = 0
    for lo, hi in contiguous_runs(positions):
        if not same_words(left[:, start:lo], right[:, start:lo]):
            return False
        start = hi
    return same_words(left[:, start:], right[:, start:])


def dose_geometry(host, donor):
    base = host.double()
    delta = donor.double() - base
    host_bytes = host.contiguous().view(torch.uint8)
    donor_bytes = donor.contiguous().view(torch.uint8)
    changed_rows = int((host_bytes != donor_bytes).any(-1).sum().item())
    distance = float(torch.linalg.vector_norm(delta).item())
    magnitude = float(torch.linalg.vector_norm(base).item())
    cosine = float((base.flatten().dot(delta.flatten()) / (distance * magnitude)).item()) if distance and magnitude else None
    if cosine is not None:
        require(-1. - 1e-12 <= cosine <= 1. + 1e-12, "row-bank radial cosine is invalid")
        cosine = min(1., max(-1., cosine))
    return {"row_count": host.shape[1], "changed_rows": changed_rows, "frobenius": distance, "radial_cosine": cosine}


class SpanExchange:
    def __init__(self, embedding, post_block16, positions, hidden):
        require(isinstance(embedding, nn.Module) and isinstance(post_block16, nn.Module)
                and embedding is not post_block16 and isinstance(positions, SourcePositions)
                and type(hidden) is int and hidden > 0, "the two native hook points or source positions are invalid")
        self.modules = dict(zip(CUTS, (embedding, post_block16), strict=True))
        self.positions, self.hidden = positions, hidden
        self.calls, self.banks, self.audit = {}, {}, None
        self._active = False

    def _observe(self, cut, output, width, keep_embedding, edit):
        module = self.modules[cut]
        require(self.calls[cut] == 0 and not module.training and not torch.is_grad_enabled()
                and isinstance(output, torch.Tensor) and output.shape == (1, width, self.hidden)
                and output.dtype == torch.bfloat16, "expected one inference call at the represented native BF16 cut")
        self.calls[cut] += 1
        native_rows = select_rows(output, self.positions.union)
        require(bool(torch.isfinite(native_rows).all()), "nonfinite native source rows")
        layout = exact_layout(output)
        covered = 1
        for stride, length in sorted((stride, length) for length, stride in zip(output.shape, output.stride(), strict=True)
                                     if length > 1):
            require(stride >= covered, "native source output has overlapping storage")
            covered += (length - 1) * stride
        if edit is None:
            full = copy_layout(output) if cut == "embedding" and keep_embedding else None
            self.banks[cut] = Bank(layout, native_rows, full)
            return None
        group, host, donor = edit
        require(layout == host.layout == donor.layout and same_words(native_rows, host.rows)
                and native_rows.shape == donor.rows.shape and native_rows.dtype == donor.rows.dtype
                and native_rows.device == donor.rows.device and bool(torch.isfinite(donor.rows).all()),
                "active host or donor native source bank differs from its passive capture")
        positions, local = self.positions.within(group)
        from_host, from_donor = select_rows(host.rows, local), select_rows(donor.rows, local)
        patched = copy_layout(output)
        start = 0
        for lo, hi in contiguous_runs(positions):
            stop = start + hi - lo
            patched[:, lo:hi] = from_donor[:, start:stop]
            start = stop
        require(exact_layout(patched) == layout and same_outside(output, patched, positions)
                and same_words(select_rows(patched, positions), from_donor),
                "splice changed unrelated words, tensor layout or the nominated donor words")
        if cut == "embedding" and group == "union":
            require(host.full_embedding is not None and donor.full_embedding is not None
                    and same_words(output, host.full_embedding) and same_words(patched, donor.full_embedding),
                    "embedding union did not reconstruct the exact opposite stock embedding words")
        self.audit = dose_geometry(from_host, from_donor)
        return patched

    @contextmanager
    def installed(self, width, *, cut=None, group=None, host=None, donor=None, keep_embedding=False):
        require(not self._active and type(width) is int and width >= self.positions.before
                and type(keep_embedding) is bool, "invalid or overlapping native span hook")
        passive = cut is None
        require((passive and group is None and host is None and donor is None)
                or (cut in CUTS and group in SETS and not keep_embedding
                    and isinstance(host, Bank) and isinstance(donor, Bank)), "invalid source bank edit")
        edits = None if passive else (group, host, donor)
        active = CUTS if passive else (cut,)
        self.calls, self.banks, self.audit = dict.fromkeys(active, 0), {}, None
        self._active = True
        hooks = []
        try:
            for name in active:
                def hook(_module, _args, output, name=name):
                    return self._observe(name, output, width, keep_embedding, edits)
                hooks.append(self.modules[name].register_forward_hook(hook))
            yield
            require(all(count == 1 for count in self.calls.values())
                    and ((passive and tuple(self.banks) == CUTS) or (not passive and self.audit is not None)),
                    "native source hooks did not see the registered cut once")
        finally:
            for hook in reversed(hooks):
                hook.remove()
            self._active = False
