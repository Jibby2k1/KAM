"""Test isolated terminal replay, physical swap, and hook cleanup."""

from contextlib import nullcontext

import torch

from cross import project, raw_same_words, terminal_adapter
from fixture_native_scores import synthetic_adapters


@torch.inference_mode()
def main():
    torch.manual_seed(693017)
    mask = torch.ones(1, 17, dtype=torch.bool)
    left = synthetic_adapters("top4-linear", mask)[-1]
    right = synthetic_adapters("top4-silu", mask)[-1]
    host = torch.randn(1, 17, 24).bfloat16()
    norm = torch.nn.RMSNorm(24, eps=1e-5).bfloat16()
    head = torch.randn(2, 24).bfloat16()
    with terminal_adapter(right) as donor:
        right(host)
    stock = left(host)
    with terminal_adapter(left) as recipient:
        same = left(host)
    assert raw_same_words(stock, same)
    direct = project(norm, head, recipient["before"], recipient["write"], nullcontext)
    assert raw_same_words(direct, torch.nn.functional.linear(norm(stock)[:, -1:, :], head)[:, 0].float())
    with terminal_adapter(left, donor["write"]):
        swapped = left(host)
    assert raw_same_words(stock[:, :-1], swapped[:, :-1])
    expected = project(norm, head, recipient["before"], donor["write"], nullcontext)
    assert raw_same_words(expected, torch.nn.functional.linear(norm(swapped)[:, -1:, :], head)[:, 0].float())
    assert not raw_same_words(stock[:, -1], swapped[:, -1])
    assert not left._forward_hooks and not left._forward_pre_hooks and not left.up._forward_hooks
    assert raw_same_words(stock, left(host))
    print("Generated native terminal crossing preserves stock, matches isolated readout and leaves prefix words untouched.")


if __name__ == "__main__":
    main()
