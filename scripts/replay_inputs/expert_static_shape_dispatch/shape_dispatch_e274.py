"""Metadata-only first-order gather dispatch for a trusted exact top-k caller."""
import torch
from torch.autograd.function import once_differentiable

from fixed_expert import fixed_oracle

WHITELIST = frozenset((32, f, 20_480) for f in (33, 48, 64, 128))


def can_dispatch(values, ids, *, trusted_nonnegative=False, cpu_fixture=False):
    if not trusted_nonnegative or values.ndim != 2 or ids.ndim != 2 or ids.shape[1] != 4:
        return False
    return (values.shape[0], values.shape[1], ids.numel()) in WHITELIST and (
        values.is_cuda or cpu_fixture and values.device.type == "cpu"
    ) and values.device == ids.device and (values.dtype, ids.dtype) == (torch.float32, torch.int64) and (
        values.layout == ids.layout == torch.strided and values.is_contiguous() and ids.is_contiguous()
        and not values.is_conj() and not values.is_neg() and not ids.is_conj() and not ids.is_neg()
    )


class FixedShapeGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, ids):
        ctx.save_for_backward(ids)
        ctx.bank, ctx.features = values.shape
        return values[ids]

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        ids, = ctx.saved_tensors
        if gradient.dtype != torch.float32 or gradient.shape != (*ids.shape, ctx.features):
            raise ValueError("fixed shape adjoint requires FP32 cotangents")
        if gradient.is_cuda:
            from fixed_expert_triton import run
            result = run(torch, ids, gradient, ctx.bank, ctx.features)
        else:
            result = fixed_oracle(gradient, ids, bank=ctx.bank)
        return result, None


def dispatch(values, ids, *, trusted_nonnegative=False, cpu_fixture=False):
    if can_dispatch(values, ids, trusted_nonnegative=trusted_nonnegative, cpu_fixture=cpu_fixture):
        return FixedShapeGather.apply(values, ids)
    return values[ids]
