"""Observe or exchange BF16 source-position components after the native adapter.

The X/U choice changes the outgoing bank, not the recipient attention input.
This helper binds tensor geometry. Its caller binds checkpoint, article, host and site.
"""
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn

from cube_hooks import CORNERS, HOSTS, represented_add
from span_exchange import SETS, SourcePositions, contiguous_runs, same_outside, select_rows
from up_exchange import NATIVE_DTYPES, copy_layout, exact_layout, require, same_words


@dataclass(frozen=True)
class SourceBank:
    positions: SourcePositions
    layouts: tuple
    incoming: torch.Tensor
    up: torch.Tensor
    outgoing: torch.Tensor


@dataclass(frozen=True)
class EditAudit:
    group: str
    rows: int
    changed_outgoing_rows: int
    self_replay_exact: bool


def matching_words(left, right):
    return (isinstance(left, SourceBank) and isinstance(right, SourceBank)
            and left.positions == right.positions and left.layouts == right.layouts
            and same_words(left.incoming, right.incoming) and same_words(left.up, right.up)
            and same_words(left.outgoing, right.outgoing))


def validate_bank(bank, template):
    require(isinstance(bank, SourceBank) and bank.positions == template.positions
            and bank.layouts == template.layouts, "donor source bank has a different native cut or range")
    for name in ("incoming", "up", "outgoing"):
        value, expected = getattr(bank, name), getattr(template, name)
        require(isinstance(value, torch.Tensor) and value.shape == expected.shape and value.dtype == expected.dtype
                and value.device == expected.device and bool(torch.isfinite(value).all()),
                "donor source bank has invalid represented operands")
    require(same_words(represented_add(bank.incoming, bank.up), bank.outgoing),
            "donor source diagonal failed exact BF16 cast/add")


def recombine_worlds(stock):
    """Return the four crossed donor words on the immutable full source union."""
    require(type(stock) is dict and set(stock) == set(HOSTS) and all(isinstance(bank, SourceBank) for bank in stock.values()),
            "expected the two registered stock source banks")
    removed, sham = (stock[host] for host in HOSTS)
    validate_bank(removed, removed)
    validate_bank(sham, removed)
    pairings = ((removed, removed), (removed, sham), (sham, removed), (sham, sham))
    result = {corner: represented_add(x.incoming, u.up) for corner, (x, u) in zip(CORNERS, pairings, strict=True)}
    require(all(bool(torch.isfinite(row).all()) for row in result.values()), "crossed source bank became nonfinite")
    return result


def finite_width_tensor(tensor, shape, dtypes, device=None):
    return (isinstance(tensor, torch.Tensor) and tensor.shape == shape and tensor.dtype in dtypes
            and (device is None or tensor.device == device) and bool(torch.isfinite(tensor).all()))


def disjoint_storage(tensor):
    covered = 1
    for stride, length in sorted((stride, length) for length, stride in zip(tensor.shape, tensor.stride(), strict=True)
                                 if length > 1):
        if stride < covered:
            return False
        covered += (length-1)*stride
    return True


class SourceComponentExchange:
    """Capture stock source banks and optionally recombine them on one named range."""

    def __init__(self, adapter, positions, hidden):
        require(isinstance(adapter, nn.Module) and isinstance(getattr(adapter, "qkv", None), nn.Linear)
                and isinstance(getattr(adapter, "up", None), nn.Linear) and adapter.qkv is not adapter.up
                and isinstance(positions, SourcePositions) and type(hidden) is int and hidden > 0,
                "the native adapter hook points or source positions are invalid")
        self.adapter, self.positions, self.hidden = adapter, positions, hidden
        self._active = False
        self.calls, self.last, self.issued_rows, self.audit = {}, None, None, None

    @contextmanager
    def installed(self, width, *, group=None, reference=None, x_donor=None, u_donor=None):
        require(not self._active and type(width) is int and width > self.positions.before,
                "the source exchange is already installed or the receiver is outside the native width")
        require(reference is None or isinstance(reference, SourceBank), "invalid true-host stock reference")
        require((group is None and x_donor is None and u_donor is None)
                or (group in SETS and reference is not None and (x_donor is not None or u_donor is not None)),
                "an isolated source edit needs a registered group, host reference and at least one donor")
        if group is not None:
            positions, local = self.positions.within(group)
        shape = (1, width, self.hidden)
        self.calls = dict.fromkeys(("adapter_input", "qkv", "up", "adapter_output"), 0)
        self.last, self.issued_rows, self.audit = None, None, None
        incoming = up = x_layout = u_layout = None

        def begin(_module, args):
            nonlocal incoming, x_layout
            require(self.calls["adapter_input"] == 0 and len(args) == 1 and not self.adapter.training
                    and not torch.is_grad_enabled() and not getattr(self.adapter, "cache_enabled", False)
                    and getattr(self.adapter, "cache", None) is None
                    and finite_width_tensor(args[0], shape, (torch.bfloat16,)),
                    "expected one finite batch-one BF16 native adapter input in uncached inference")
            x_layout = exact_layout(args[0])
            incoming = args[0].detach().clone()
            self.calls["adapter_input"] += 1

        def mark_qkv(_module, _args, output):
            require(self.calls["adapter_input"] == 1 and self.calls["qkv"] == self.calls["up"] == 0
                    and isinstance(output, torch.Tensor), "native Q/K/V projection order changed")
            self.calls["qkv"] += 1

        def observe_up(_module, _args, output):
            nonlocal up, u_layout
            require(self.calls["qkv"] == 1 and self.calls["up"] == 0
                    and finite_width_tensor(output, shape, NATIVE_DTYPES, incoming.device),
                    "the native host did not issue one finite additive up after Q/K/V")
            u_layout = exact_layout(output)
            up = output.detach().clone()
            self.calls["up"] += 1

        def finish(_module, _args, native):
            require(self.calls["up"] == 1 and self.calls["adapter_output"] == 0
                    and finite_width_tensor(native, shape, (torch.bfloat16,), incoming.device)
                    and same_words(native, represented_add(incoming, up)),
                    "the complete true-host native output failed exact BF16 cast/add")
            self.calls["adapter_output"] += 1
            output_layout = exact_layout(native)
            self.last = SourceBank(self.positions, (x_layout, u_layout, output_layout),
                                   *(select_rows(tensor, self.positions.union) for tensor in (incoming, up, native)))
            if reference is not None:
                require(matching_words(reference, self.last), "true-host stock source words or native layouts changed")
            if group is None:
                return None
            require(disjoint_storage(native), "native outgoing residual has overlapping storage")
            for donor in (x_donor, u_donor):
                if donor is not None:
                    validate_bank(donor, self.last)
            x = self.last if x_donor is None else x_donor
            u = self.last if u_donor is None else u_donor
            chosen_x, chosen_u = select_rows(x.incoming, local), select_rows(u.up, local)
            replacement = represented_add(chosen_x, chosen_u)
            require(bool(torch.isfinite(replacement).all()), "planned crossed source output became nonfinite")
            original = select_rows(self.last.outgoing, local)
            patched = copy_layout(native)
            start = 0
            for lo, hi in contiguous_runs(positions):
                stop = start + hi-lo
                patched[:, lo:hi] = replacement[:, start:stop]
                start = stop
            self.issued_rows = select_rows(patched, positions)
            require(exact_layout(patched) == output_layout and same_outside(native, patched, positions)
                    and same_words(self.issued_rows, replacement), "edit changed unrelated positions, layout or selected words")
            self_replay = (same_words(chosen_x, select_rows(self.last.incoming, local))
                           and same_words(chosen_u, select_rows(self.last.up, local)))
            require(not self_replay or same_words(patched, native), "native full-word self replay failed")
            changed = (self.issued_rows.contiguous().view(torch.uint8) != original.contiguous().view(torch.uint8)).any(-1)
            self.audit = EditAudit(group, len(positions), int(changed.sum().item()), self_replay)
            return patched

        self._active = True
        handles = []
        try:
            handles.append(self.adapter.register_forward_pre_hook(begin, prepend=True))
            handles.append(self.adapter.qkv.register_forward_hook(mark_qkv))
            handles.append(self.adapter.up.register_forward_hook(observe_up))
            handles.append(self.adapter.register_forward_hook(finish))
            yield self
            require(all(count == 1 for count in self.calls.values()) and self.last is not None
                    and (group is None or self.audit is not None), "incomplete single native source capture")
        except BaseException:
            self.calls, self.last, self.issued_rows, self.audit = {}, None, None, None
            raise
        finally:
            for handle in reversed(handles):
                handle.remove()
            self._active = False
            incoming = up = None
