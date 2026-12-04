"""A single outgoing-row replacement after the native adapter and its passive audit."""

from contextlib import contextmanager
from dataclasses import replace

import torch

from up_exchange import (RowWrite, SingleUpExchange, copy_layout, exact_layout, represented_add,
                         require, same_except, same_words)


HOSTS = ("removed", "sham")
CORNERS = ("RR", "RS", "SR", "SS")
HOST_CORNERS = dict(zip(HOSTS, ("RR", "SS"), strict=True))


def recombine(stock):
    """Apply the original residual add to all x/write donor choices."""
    require(type(stock) is dict and set(stock) == set(HOSTS), "expected the two registered donor worlds")
    removed, sham = (stock[host] for host in HOSTS)
    common = removed.batch, removed.row, removed.full_layout
    require(all(isinstance(word, RowWrite) and (word.batch, word.row, word.full_layout) == common and word.alpha == 0.
                and same_words(word.stock_up, word.issued_up)
                and same_words(represented_add(word.incoming, word.stock_up), word.outgoing)
                for word in (removed, sham)), "native donor rows do not share an exact unedited boundary")
    return {key: represented_add(x.incoming, u.stock_up) for key, x, u in (
        ("RR", removed, removed), ("RS", removed, sham), ("SR", sham, removed), ("SS", sham, sham))}


def matched_capture(expected, actual):
    return (isinstance(actual, RowWrite) and isinstance(expected, RowWrite)
            and (actual.batch, actual.row, actual.full_layout, actual.alpha) ==
                (expected.batch, expected.row, expected.full_layout, expected.alpha)
            and all(same_words(getattr(actual, name), getattr(expected, name))
                    for name in ("incoming", "stock_up", "issued_up", "outgoing")))


def move_reference(reference, device):
    return replace(reference, **{name: getattr(reference, name).to(device) for name in
                                 ("incoming", "stock_up", "issued_up", "outgoing")})


class OutgoingRowExchange:
    """Keep native x and up, then optionally substitute one represented result."""

    def __init__(self, adapter, row, *, batch=0):
        self.passive = SingleUpExchange(adapter, row, batch=batch)
        self.calls, self.last, self.represented = 0, None, None

    @contextmanager
    def installed(self, reference=None, outgoing=None):
        require(reference is None or isinstance(reference, RowWrite), "invalid paired host reference")
        require(outgoing is None or reference is not None, "an outgoing edit requires its exact native host reference")
        require(not self.passive._active, "the outgoing observer is already installed")
        self.calls, self.last, self.represented = 0, None, None

        def issue(_adapter, _args, native):
            # Registered after the passive hook, which checked the full original add.
            observed = self.passive.last
            require(self.calls == 0 and self.passive.calls == 1 and observed is not None,
                    "the native passive observer must finish before the outgoing edit")
            require(reference is None or matched_capture(reference, observed), "the host stock boundary did not replay exactly")
            row = native[observed.batch, observed.row]
            require(same_words(row, observed.outgoing), "the unedited outgoing row changed after native observation")
            edited = native
            if outgoing is not None:
                require(isinstance(outgoing, torch.Tensor) and outgoing.shape == row.shape and outgoing.dtype == row.dtype
                        and outgoing.device == row.device and bool(torch.isfinite(outgoing).all()),
                        "the planned replacement is not a finite represented row")
                edited = copy_layout(native)
                edited[observed.batch, observed.row] = outgoing
                require(exact_layout(edited) == exact_layout(native) and same_except(edited, native, observed.batch, observed.row)
                        and same_words(edited[observed.batch, observed.row], outgoing),
                        "the outgoing edit changed another row, its layout or the represented replacement")
            self.calls = 1
            self.represented = edited[observed.batch, observed.row].detach().clone()
            return edited if outgoing is not None else None

        try:
            with self.passive.installed():
                handle = self.passive.adapter.register_forward_hook(issue)
                try:
                    yield self
                finally:
                    handle.remove()
            require(self.calls == 1 and self.represented is not None, "the outgoing row was not verified exactly once")
            self.last = self.passive.last
        except BaseException:
            self.calls, self.last, self.represented = 0, None, None
            raise
