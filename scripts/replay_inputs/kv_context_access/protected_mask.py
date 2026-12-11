"""Intervene on direct access to old tokens without changing the sequence."""
from contextlib import contextmanager

import torch


def causal_mask(hidden, old_tokens, allow_old, allowed_rows=None):
    length = hidden.shape[1]
    position = torch.arange(length, device=hidden.device)
    blocked = position[None, :] > position[:, None]
    if not allow_old or allowed_rows is not None:
        old_key = (position[None, :] < old_tokens) & (position[None, :] != 0)
        recent_query = position[:, None] >= old_tokens
        if allow_old:
            allowed = torch.zeros(length, dtype=torch.bool, device=hidden.device)
            allowed[list(allowed_rows)] = True
            recent_query = recent_query & ~allowed[:, None]
        blocked = blocked | (old_key & recent_query)
    mask = hidden.new_zeros((1, 1, length, length))
    return mask.masked_fill(blocked[None, None], torch.finfo(hidden.dtype).min)


@contextmanager
def layer_policy(core, enabled, old_tokens=64, allowed_rows=None):
    """Allow recent query access to old positions only within enabled blocks."""
    handles = []
    masks = {}

    def attach(allow_old):
        def hook(_module, args, kwargs):
            hidden = args[0] if args else kwargs["hidden_states"]
            key = (hidden.device, hidden.dtype, hidden.shape[1], allow_old)
            if key not in masks:
                masks[key] = causal_mask(hidden, old_tokens, allow_old, allowed_rows)
            return args, {**kwargs, "attention_mask": masks[key]}
        return hook

    try:
        for index, block in enumerate(core.layers):
            handles.append(block.register_forward_pre_hook(attach(index in enabled), with_kwargs=True))
        yield
    finally:
        for handle in handles:
            handle.remove()
