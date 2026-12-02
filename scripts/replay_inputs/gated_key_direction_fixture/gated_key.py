"""Parameter-matched continuous direction and temperature changes for a projected key."""

import torch
from torch import nn
from torch.nn import functional as F

from context_qk import FixedCausalQK


POLICIES = ("direction", "temperature")


def condition_key(keys, scalar, policy):
    if policy not in POLICIES:
        raise ValueError("Unsupported key conditioning")
    dtype = torch.float64 if keys.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=keys.device.type, enabled=False):
        x = keys.to(dtype)
        t = scalar.to(dtype).tanh()
        if policy == "temperature":
            return (x * t.exp()).to(keys.dtype)
        # SiLU leaves a zero coordinate at zero. Retain that signed input zero.
        mixed = torch.where(x == 0, x, x + t * (F.silu(x) - x))
        ref = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
        norm = torch.linalg.vector_norm(mixed, dim=-1, keepdim=True)
        valid = norm > 0
        scale = ref / torch.where(valid, norm, torch.ones_like(norm))
        original_or_restored = torch.where(valid, mixed * scale, x)
    return original_or_restored.to(keys.dtype)


class GatedCausalKey(FixedCausalQK):
    """Share the original causal QKV and output maps, with one learned key scalar."""

    def __init__(self, original, policy):
        super().__init__(original, "identity")
        if policy not in POLICIES:
            raise ValueError("Unsupported key conditioning")
        self.policy = policy
        self.key_scalar = nn.Parameter(original.in_proj_weight.new_zeros(()))

    def conditioned(self, q, k, v):
        return q, condition_key(k, self.key_scalar, self.policy), v
