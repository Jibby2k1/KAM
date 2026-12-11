"""Keep a fixed older key in otherwise closed layers."""
from contextlib import contextmanager

import torch


@contextmanager
def keep_old_key(core, open_layers, keep, boundary=64):
    handles = []
    cache = {}

    def attach(open_layer):
        def hook(_module, args, kwargs):
            hidden = args[0] if args else kwargs["hidden_states"]
            key = (hidden.device, hidden.dtype, hidden.shape[1], open_layer)
            if key not in cache:
                indices = torch.arange(hidden.shape[1], device=hidden.device)
                blocked = indices[None, :] > indices[:, None]
                if not open_layer:
                    retained = indices == keep
                    inaccessible = (indices < boundary) & ~retained
                    blocked = blocked | ((indices[:, None] >= boundary) & inaccessible[None, :])
                cache[key] = hidden.new_zeros((1, 1, len(indices), len(indices))).masked_fill(
                    blocked[None, None], torch.finfo(hidden.dtype).min)
            return args, {**kwargs, "attention_mask": cache[key]}
        return hook

    try:
        for index, block in enumerate(core.layers):
            handles.append(block.register_forward_pre_hook(attach(index in open_layers), with_kwargs=True))
        yield
    finally:
        for handle in handles:
            handle.remove()
