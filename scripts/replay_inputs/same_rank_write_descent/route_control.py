"""Reuse the native live-token route with only its query branch and up map varied."""

from contextlib import contextmanager
from copy import deepcopy

import torch

from kam_live_token_factorial import LiveTokenAdapter
from same_rank_core import SameRankUp

ROUTES = {"soft-odd": (False, False), "top4-odd": (True, False), "top4-silu": (True, True)}


def half_branch(_module, _inputs, branch):
    """SiLU's odd component in real arithmetic, issued in the original branch dtype."""
    return branch * 0.5


@contextmanager
def fixed_route_write(archived, basis, route):
    """Hold archive inputs, key/value matrices and masks fixed across the three routes."""
    if not isinstance(archived, LiveTokenAdapter) or route not in ROUTES:
        raise ValueError("expected an archived live-token adapter and one nominated route")
    if archived.cache_enabled or archived.cache is not None or archived.mask is not None:
        raise ValueError("install the route on an untouched adapter before its first input")
    adapter = deepcopy(archived).requires_grad_(False)
    adapter.eval()
    sparse, silu = ROUTES[route]
    adapter.sparse.fill_(sparse)
    adapter.silu.fill_(silu)
    adapter.up = SameRankUp.from_linear(adapter.up, basis).to(device=archived.up.weight.device)
    handle = None if silu else adapter.query_in.register_forward_hook(half_branch)
    try:
        yield adapter
    finally:
        if handle is not None:
            handle.remove()
