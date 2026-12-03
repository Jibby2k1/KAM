"""Exercise the attention-value contribution identity and exact output splice."""

import torch

from edge_read import receiver_edit, same_words, source_positions, splice, zero_senders


def fixture():
    generator = torch.Generator().manual_seed(731201)
    batch, heads, width, coords = 2, 4, 8, 3
    values = torch.randn(batch, width, heads, coords, generator=generator).transpose(1, 2)
    scores = torch.randn(batch, heads, width, width, generator=generator, dtype=torch.float64)
    indices = torch.arange(width)
    causal = indices[None, :] <= indices[:, None]
    protected = causal & ((indices[None, :] % 2 == 0) | (indices[:, None] == indices[None, :]))
    senders, start = (1, 3), 5
    edited_v = zero_senders(values, senders)
    others = tuple(i for i in range(width) if i not in senders)
    assert values.stride() == edited_v.stride()
    assert same_words(values[..., others, :], edited_v[..., others, :])
    assert int(edited_v[..., senders, :].count_nonzero()) == 0

    def read(mask, v):
        return (scores.masked_fill(~mask, -torch.inf).softmax(-1) @ v.double()).transpose(1, 2)

    flash, flash_zero = (read(causal, v) for v in (values, edited_v))
    base, base_zero = (read(protected, v) for v in (values, edited_v))
    expected = causal.to(torch.float64)
    expected = scores.masked_fill(~expected.bool(), -torch.inf).softmax(-1)[..., senders] @ values.double()[..., senders, :]
    torch.testing.assert_close(flash - flash_zero, expected.transpose(1, 2), atol=1e-14, rtol=1e-14)

    cut = splice(flash, receiver_edit(flash, flash_zero, start), start)
    assert same_words(cut[:, :start], flash[:, :start])
    assert same_words(cut[:, start:], flash_zero[:, start:])
    # Native restoration combines reflected representable BF16 writes in FP32.
    restored = receiver_edit(base.bfloat16(), base_zero.bfloat16(), start,
                             flash=flash.bfloat16(), flash_zero=flash_zero.bfloat16())
    expected = (base_zero.bfloat16()[:, start:].float() +
                (flash.bfloat16()[:, start:].float() - flash_zero.bfloat16()[:, start:].float())).bfloat16()
    assert same_words(restored, expected)
    assert same_words(splice(base.bfloat16(), restored, start)[:, :start], base.bfloat16()[:, :start])

    evidence, background = source_positions((0, 3), (2, 1), 14, 4)
    assert evidence == (1, 2, 3, 12, 13)
    assert background == (4, 8, 9, 10, 11)

    for action in (lambda: zero_senders(values, (3, 1)), lambda: zero_senders(values, (8,)),
                   lambda: receiver_edit(base, base_zero, width),
                   lambda: receiver_edit(base, base_zero, start, flash=flash),
                   lambda: source_positions((0, 3), (2, 3), 14, 4)):
        try:
            action()
        except ValueError:
            pass
        else:
            raise AssertionError("invalid position or replay was admitted")
    print("Verified masked contribution, native BF16 receiver splice and exact outside-prefix words")


if __name__ == "__main__":
    fixture()
