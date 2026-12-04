"""Generated-only checks for exact native replay and the FP32 suffix."""

import argparse
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from frozen_suffix import FrozenShadow, edit_rows, fp32_causal_attention, native_words, same_words, take_boundary


class StockOnly:
    def reset(self):
        pass

    def context(self, mask, active):
        assert mask.dtype == torch.bool and mask.all() and active is False


@contextmanager
def mixed(device):
    with torch.autocast(device.type, dtype=torch.bfloat16):
        yield


def direct_words(model, prompt, target, device):
    ids = torch.tensor([prompt + target[:-1]], dtype=torch.long, device=device)
    positions = torch.arange(ids.size(1), device=device).unsqueeze(0)
    tokens = torch.tensor(target, dtype=torch.long, device=device)
    with torch.inference_mode(), mixed(device):
        hidden = model.model(input_ids=ids, attention_mask=torch.ones_like(ids, dtype=torch.bool),
                             position_ids=positions, use_cache=False, past_key_values=None).last_hidden_state
        logits = model.lm_head(hidden[0, len(prompt) - 1:])
    return F.log_softmax(logits.float(), dim=-1).gather(1, tokens[:, None]).squeeze(1)


def local_fixture():
    stock = torch.arange(56).reshape(1, 7, 8).to(torch.bfloat16)
    patch = torch.zeros(3, 8, dtype=torch.bfloat16)
    issued = edit_rows(stock, (0, 2, 4), patch)
    assert same_words(issued[:, [0, 2, 4]], patch.unsqueeze(0))
    assert same_words(issued[:, [1, 3, 5, 6]], stock[:, [1, 3, 5, 6]])
    assert torch.any(stock != issued)
    generator = torch.Generator().manual_seed(773)
    query = torch.randn(1, 4, 6, 8, generator=generator, requires_grad=True)
    key = torch.randn(1, 2, 6, 8, generator=generator, requires_grad=True)
    value = torch.randn(1, 2, 6, 8, generator=generator, requires_grad=True)
    module = SimpleNamespace(is_causal=True, num_key_value_groups=2)
    scale = 8 ** -.5
    fast, _ = fp32_causal_attention(module, query, key, value, None, scaling=scale)
    scores = (query @ key.repeat_interleave(2, dim=1).transpose(-1, -2)) * scale
    causal = torch.ones(6, 6, dtype=torch.bool).tril()
    dense = (scores.masked_fill(~causal, float("-inf")).softmax(-1) @ value.repeat_interleave(2, dim=1)).transpose(1, 2)
    assert torch.allclose(fast, dense, rtol=2e-6, atol=2e-7)
    reference_grads = torch.autograd.grad(dense.square().sum(), (query, key, value))
    replay_grads = torch.autograd.grad(fast.square().sum(), (query, key, value))
    for expected, measured in zip(reference_grads, replay_grads, strict=True):
        error = (expected.double() - measured.double()).abs()
        expected = expected.double()
        assert error.norm() <= 3e-6 * max(1., float(expected.norm()))
        assert error.max() <= 2e-5 * max(1., float(expected.abs().max()))


def registered_fixture(device, root=None, widths=(96,)):
    if root is None:
        from transformers.models.llama.configuration_llama import LlamaConfig
        from transformers.models.llama.modeling_llama import LlamaForCausalLM

        torch.manual_seed(61015)
        config = LlamaConfig(vocab_size=128, hidden_size=128, intermediate_size=320,
                             num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192)
        config._attn_implementation = "sdpa"
        model = LlamaForCausalLM(config).to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
        cut = 2
    else:
        from kam_adapter_preservation import load_registered_model

        model, _ = load_registered_model(root)
        cut = 16
    shadow = FrozenShadow(model, cut)
    stock = StockOnly()
    for width in widths:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        prompt = [((position * 47) % 77) + 5 for position in range(width - 1)]
        target = [17, 28]
        bank_positions = {"W": tuple(range(7, 15)), "C": tuple(range(33, 41))}
        kwargs = dict(first_suffix=cut, device=device)
        boundary = take_boundary(model, stock, lambda: mixed(device), prompt, target, **kwargs)
        expected = direct_words(model, prompt, target, device)
        resumed = native_words(model, lambda: mixed(device), cut, boundary)
        assert same_words(expected, resumed)
        future = take_boundary(model, stock, lambda: mixed(device), prompt, [18, 28], **kwargs)
        for source in bank_positions.values():
            assert same_words(boundary.stock[:, source], future.stock[:, source])
        repeated, gradient = shadow.gradients(boundary, bank_positions)
        shadow.recompute = False
        plain = shadow.score_native_state(boundary)
        assert same_words(repeated, plain)
        shadow.recompute = True
        high = .30
        for name, orientation in product(("W", "C"), (1, -1)):
            generator = torch.Generator().manual_seed(1550 + orientation)
            direction = torch.randn(gradient[name].shape, generator=generator) + .1
            scaled, differences = shadow.central_difference(boundary, bank_positions[name], direction, high)
            predicted = float((gradient[name].double() * scaled.double()).sum())
            assert all(abs(finite - predicted) <= .001 + .10 * max(abs(predicted), abs(finite)) for finite in differences)
        for source in bank_positions.values():
            before = boundary.stock[:, source].cpu().squeeze(0)
            edited = edit_rows(boundary.stock, source, (before.float() + .1).bfloat16())
            actual = native_words(model, lambda: mixed(device), cut, boundary, edited)
            alternative = shadow.score_native_state(boundary, edited)
            assert torch.isfinite(actual).all() and torch.isfinite(alternative).all()
        memory = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        print(f"Generated width={width}: native parity, causal banks and FP32 gradients; peak CUDA bytes={memory}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--transformers-fixture", action="store_true")
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--registered-root", type=Path)
    cli.add_argument("--widths", type=int, nargs="+", default=[96])
    args = cli.parse_args()
    torch.set_num_threads(1)
    local_fixture()
    print("Generated local FP32 GQA attention, write words and gradient checks passed.", flush=True)
    if args.transformers_fixture or args.registered_root:
        registered_fixture(torch.device(args.device), args.registered_root, args.widths)


if __name__ == "__main__":
    main()
