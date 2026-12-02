"""Backward-only replacement for the registered K1 advanced gather."""
import numpy as np
import torch
from torch.autograd.function import once_differentiable


BANK, FEATURES, TOPK, MAX_FLAT = 32, 48, 4, 20_480


def fixed_oracle(grad, index, bank=BANK):
    # Each support has an independent FP32 left fold in flattened slot order.
    # Visit the original coordinates directly. The CUDA implementation sorts
    # equal support IDs stably and uses no CPU implementation code.
    index = index.detach().cpu().contiguous().numpy().reshape(-1)
    flat = grad.detach().cpu().contiguous().numpy().reshape(len(index), grad.shape[-1])
    if np.any(index < 0) or np.any(index >= bank) or flat.dtype != np.float32:
        raise ValueError("oracle requires nonnegative in-range routes and FP32 gradients")
    result = np.zeros((bank, flat.shape[1]), dtype=np.float32)
    for route, row in zip(index, flat, strict=True):
        np.add(result[route], row, out=result[route])
    return torch.from_numpy(result)


def registered(values, indices):
    return (values.shape == (BANK, FEATURES) and values.dtype == torch.float32 and values.is_contiguous()
            and values.layout == torch.strided and indices.ndim == 2 and indices.shape[1] == TOPK
            and 0 < indices.numel() <= MAX_FLAT and indices.is_contiguous() and indices.dtype == torch.long
            and values.device == indices.device and not values.is_conj() and not values.is_neg())


class _FixedGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, indices):
        ctx.save_for_backward(indices)
        return values[indices]

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        indices, = ctx.saved_tensors
        if grad_output.dtype != torch.float32 or grad_output.shape != (*indices.shape, FEATURES):
            raise ValueError("registered gather requires FP32 output cotangents")
        if grad_output.is_cuda:
            from fixed_expert_triton import run
            return run(torch, indices, grad_output, BANK, FEATURES), None
        return fixed_oracle(grad_output, indices), None


def experimental_gather(values, indices, *, cpu_oracle=False):
    # Only the source-pinned exact top-k router and generated admission fixtures
    # may authorize these known nonnegative, in-range index tensors.
    if not registered(values, indices) or not values.is_cuda and not cpu_oracle:
        return values[indices]
    return _FixedGather.apply(values, indices)
