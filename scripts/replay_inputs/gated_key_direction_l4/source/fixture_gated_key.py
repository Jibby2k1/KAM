"""Check generated exact identity, gate derivatives and geometric controls."""

from copy import deepcopy
import json

import torch
from torch import nn

from context_qk import FixedCausalQK
from gated_key import GatedCausalKey, POLICIES, condition_key


def bits(a, b):
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def vector_checks():
    g = torch.Generator().manual_seed(251041)
    generated = torch.randn(3, 11, 2, 16, generator=g, dtype=torch.float64).transpose(1, 2)
    generated[0, :, 0, :] = 0
    generated[0, 0, 0, ::2] = -0.
    generated[1, 1, 2, 0] = -0.
    upstream = torch.randn(generated.shape, generator=g, dtype=torch.float64)
    rhs = generated.to(torch.bfloat16)
    exact_zero = {}
    derivatives = {}
    for policy in POLICIES:
        zero = torch.zeros((), dtype=torch.float64, requires_grad=True)
        x = generated.detach().requires_grad_(True)
        y = condition_key(x, zero, policy)
        xy, gp = torch.autograd.grad((y * upstream).sum(), (x, zero))
        exact_zero[policy] = bits(rhs, condition_key(rhs, zero, policy))
        assert exact_zero[policy] and bits(x, y)
        assert torch.allclose(xy, upstream, atol=1e-10, rtol=0)
        assert gp.isfinite() and abs(gp.item()) > 1e-8
        d0 = 2**-18
        finite = (
            (condition_key(x, x.new_tensor(d0), policy) - condition_key(x, x.new_tensor(-d0), policy))
            * upstream
        ).sum() / (2*d0)
        assert torch.allclose(finite, gp, atol=1e-8, rtol=1e-8)
        derivatives[policy] = gp.isfinite().item()
        moved = condition_key(x, x.new_tensor(.6), policy)
        scale = torch.linalg.vector_norm(moved, dim=-1)
        before = torch.linalg.vector_norm(x, dim=-1)
        if policy == "direction":
            assert torch.allclose(scale, before, atol=1e-12, rtol=1e-12)
            assert not torch.allclose(moved, x)
            c = torch.sum(moved*x, dim=-1, keepdim=True) / torch.square(before.unsqueeze(-1)).clamp_min(1e-12)
            assert torch.linalg.vector_norm(moved - c * x) > .1
            drift = torch.linalg.vector_norm(moved - x, dim=-1)
            gate_budget = 2 * torch.tanh(x.new_tensor(.6)) * torch.linalg.vector_norm(torch.nn.functional.silu(x) - x, dim=-1)
            assert torch.all(drift <= gate_budget + 1e-12)
        else:
            assert torch.allclose(moved, x * torch.exp(torch.tanh(x.new_tensor(.6))), atol=0, rtol=0)
            assert not torch.allclose(scale, before)
        assert bits(moved[0, 0, 0, :], x[0, 0, 0, :])
        for gvalue in (-.55, .65):
            gt = x.new_tensor(gvalue, requires_grad=True)
            center = condition_key(x, gt, policy)
            exact, = torch.autograd.grad((center * upstream).sum(), (gt,))
            left = condition_key(x, gt.detach() - d0, policy)
            right = condition_key(x, gt.detach() + d0, policy)
            assert torch.allclose(exact, ((right-left)*upstream).sum()/(2*d0), atol=1e-8, rtol=1e-8)
    return {"bf16_identity_with_signed_zeros": exact_zero, "sufficient_scalar_gradients": derivatives,
            "fp64_scalar_finite_difference_points_per_method": 3,
            "norm_and_direction_contract_passed": True}


def attention_checks():
    torch.manual_seed(251063)
    original = nn.MultiheadAttention(32, 4, dropout=0., batch_first=True).double()
    template = FixedCausalQK(deepcopy(original), "identity")
    x = torch.randn(3, 8, 32, dtype=torch.float64)
    upstream = torch.randn_like(x)
    mask = torch.ones(8, 8, dtype=torch.bool).triu(1)
    exact = {}
    reference_params = tuple(template.parameters())

    def loss_and_grad(module, params):
        y = x.detach().requires_grad_(True)
        outputs = module(y, y, y, attn_mask=mask)[0]
        grads = torch.autograd.grad((outputs * upstream).sum(), (y, *params))
        return outputs, grads

    native, grad_base = loss_and_grad(template, reference_params)
    initial_count = sum(p.numel() for p in reference_params)
    for mode in POLICIES:
        method = GatedCausalKey(deepcopy(original), mode)
        trainable = tuple(method.original.parameters())
        assert sum(p.numel() for p in method.parameters()) == initial_count + 1
        y, grads = loss_and_grad(method, (*trainable, method.key_scalar))
        assert bits(native, y)
        assert abs(grads[-1].item()) > 1e-8
        assert all(torch.allclose(a,b,atol=1e-10,rtol=0) for a,b in zip(grad_base, grads[:-1], strict=True))
        with torch.no_grad():
            method.key_scalar.fill_(.4)
            future = x.clone()
            future[:, 4:] *= 3
            original_out = method(x, x, x, attn_mask=mask)[0]
            new_out = method(future, future, future, attn_mask=mask)[0]
            assert bits(original_out[:, :4], new_out[:, :4])
            assert not bits(original_out[:, 4:], new_out[:, 4:])
        exact[mode] = True
    return {"identical_zero_gate_attention_outputs": exact, "parameter_difference_per_layer": 1,
            "input_and_original_weight_gradients_passed": True, "generated_causal_mutation_passed": True}


if __name__ == "__main__":
    assert __debug__
    torch.set_num_threads(1)
    print(json.dumps({**vector_checks(), **attention_checks()}, sort_keys=True, indent=2))
