"""Check combined native read and write observation with the exact BF16 adapter."""

import torch

from capture import NativeScoreCapture, WriteCapture, raw_same_words
from fixture_native_scores import synthetic_adapters


@torch.inference_mode()
def main():
    torch.manual_seed(730001)
    for arm in ("top4-linear", "top4-silu"):
        mask = torch.ones(1, 13, dtype=torch.bool)
        adapters = synthetic_adapters(arm, mask)
        x = torch.randn(1, 13, 24).bfloat16()

        def evaluate():
            hidden = x
            for layer in adapters:
                hidden = layer(hidden)
            return hidden

        baseline = evaluate()
        scoring = NativeScoreCapture(adapters)
        writing = WriteCapture(adapters, write_width=24)
        for _ in range(2):
            with writing.installed(), scoring.installed(mask):
                observed = evaluate()
            assert raw_same_words(baseline, observed)
            assert scoring.calls == (1, 1, 1, 1)
            context, write = writing.last
            assert context.shape == (4, 64) and write.shape == (4, 24)
            assert context.dtype == write.dtype == torch.bfloat16
        for adapter in adapters:
            for module in (adapter, adapter.up, adapter.out):
                assert not module._forward_hooks and not module._forward_pre_hooks

        try:
            with writing.installed():
                adapters[1](x)
        except ValueError as error:
            assert "registered order" in str(error)
        else:
            raise AssertionError("skipping the first adapter was accepted")
        assert all(not adapter._forward_pre_hooks for adapter in adapters)
    print("Native BF16 read/write parity, layer order and hook cleanup passed.")


if __name__ == "__main__":
    main()
