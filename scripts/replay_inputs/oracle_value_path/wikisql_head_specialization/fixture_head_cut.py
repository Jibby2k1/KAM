"""Check generated BF16 GQA query slots, shared-value siblings, and O-input fidelity."""

from pathlib import Path
import sys

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wikisql_edge_bundle"))
from edge_read import receiver_edit, same_words, splice, zero_senders
from head_cut import LLAMA_HEAD_LAYOUT, selective_evidence_deletion, splice_query_heads


def reject(action, phrase):
    try:
        action()
    except ValueError as error:
        assert phrase in str(error), str(error)
    else:
        raise AssertionError("invalid GQA geometry or an inexact control was admitted")


def generated_flash(q, k, values):
    return F.scaled_dot_product_attention(
        q, k, values, is_causal=True, dropout_p=0., enable_gqa=True,
    ).transpose(1, 2).contiguous()


def verify_architecture():
    generator = torch.Generator().manual_seed(731201)
    batch, width, receiver = 2, 12, 8
    heads, kv_heads, dimension = LLAMA_HEAD_LAYOUT
    q = torch.randn(batch, width, heads, dimension, generator=generator, dtype=torch.bfloat16).transpose(1, 2)
    k = torch.randn(batch, kv_heads, width, dimension, generator=generator, dtype=torch.bfloat16)
    v = torch.randn(batch, width, kv_heads, dimension, generator=generator, dtype=torch.bfloat16).transpose(1, 2)
    # K and V need not have the same physical strides. Each call retains its own native layout.
    assert k.stride() != v.stride()
    senders, chosen, siblings = (1, 3, 6), (1, 4, 31), (0, 5, 30)
    recorded = []
    source = v.clone(memory_format=torch.preserve_format)

    def recorded_read(q_arg, k_arg, value_arg):
        assert q_arg is q and k_arg is k
        assert value_arg.shape == v.shape and value_arg.stride() == v.stride()
        recorded.append(value_arg)
        return generated_flash(q_arg, k_arg, value_arg)

    def cut(selected, *, evidence=senders, same_value=False, values=v, read=recorded_read):
        return selective_evidence_deletion(read, q, k, values, senders=evidence, receiver=receiver,
                                           query_heads=selected, same_value=same_value)

    stock = generated_flash(q, k, v)
    zeroed = generated_flash(q, k, zero_senders(v, senders))
    edited, audit = cut(chosen)
    assert recorded[0] is v and len(recorded) == 2 and recorded[1] is not v
    assert same_words(v, source) and same_words(recorded[1], zero_senders(source, senders))
    others = tuple(position for position in range(width) if position not in senders)
    assert same_words(recorded[1][:, :, others], source[:, :, others])
    assert not recorded[1][:, :, senders].count_nonzero()
    assert edited.shape == stock.shape and edited.stride() == stock.stride()
    assert same_words(stock[:, :receiver], edited[:, :receiver])
    assert audit == {"action": "cut", "query_head_count": 3, "receiver_count": 4,
                     "unregistered_receiver_words_exact": True, "unselected_query_head_words_exact": True}

    flattened = edited.reshape(batch, width, heads * dimension)
    stock_flat = stock.reshape_as(flattened)
    zero_flat = zeroed.reshape_as(flattened)
    for head in range(heads):
        span = slice(head * dimension, (head + 1) * dimension)
        expected = zero_flat if head in chosen else stock_flat
        assert same_words(flattened[:, receiver:, span], expected[:, receiver:, span])
    sharing = heads // kv_heads
    for target, sibling in zip(chosen, siblings, strict=True):
        assert target // sharing == sibling // sharing
        assert not same_words(stock[:, receiver:, target], zeroed[:, receiver:, target])
        assert not same_words(stock[:, receiver:, sibling], zeroed[:, receiver:, sibling])
        assert same_words(edited[:, receiver:, sibling], stock[:, receiver:, sibling])

    # Both extremes agree byte-for-byte with the existing single-rectangle edge primitive.
    full, full_audit = cut(tuple(range(heads)))
    expected = splice(stock, receiver_edit(stock, zeroed, receiver), receiver)
    assert same_words(full, expected) and full_audit["query_head_count"] == heads
    recorded.clear()
    none, none_audit = cut(())
    assert same_words(none, stock) and len(recorded) == 1 and none_audit["action"] == "native"
    recorded.clear()
    empty_evidence, empty_audit = cut(chosen, evidence=())
    assert same_words(empty_evidence, stock) and len(recorded) == 1 and empty_audit["action"] == "native"
    recorded.clear()
    same, same_audit = cut(chosen, same_value=True)
    assert len(recorded) == 2 and recorded[0] is v and recorded[1] is not v and same_words(v, recorded[1])
    assert same_words(same, stock) and same_audit["action"] == "same_value"

    already_zero = zero_senders(v, senders)
    unchanged, _ = cut(chosen, values=already_zero)
    assert same_words(unchanged, generated_flash(q, k, already_zero))

    # Issue all variants through one fixed native-shape O call per forward.
    projection = torch.nn.Linear(heads * dimension, 23, bias=False, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        projection.weight.copy_(torch.randn(projection.weight.shape, generator=generator, dtype=torch.bfloat16) * .02)
    calls = []
    hook = projection.register_forward_pre_hook(lambda _, args: calls.append(args[0].shape))
    try:
        projected = [projection(words.reshape_as(flattened)) for words in (stock, edited, full, expected, none, same)]
    finally:
        hook.remove()
    assert calls == [flattened.shape] * len(projected)
    assert all(same_words(projected[0][:, :receiver], candidate[:, :receiver]) for candidate in projected)
    assert same_words(projected[2], projected[3]) and same_words(projected[0], projected[4])
    assert same_words(projected[0], projected[5]) and not same_words(projected[0], projected[1])

    reject(lambda: cut((0, 0)), "unique")
    reject(lambda: cut((True,)), "integer")
    reject(lambda: cut((heads,)), "in bounds")
    reject(lambda: cut(chosen, evidence=(receiver,)), "in bounds")
    reject(lambda: cut(chosen, read=lambda q, k, v: generated_flash(q, k, v).float()), "unweighted")
    reject(lambda: selective_evidence_deletion(recorded_read, q, k, v, senders=senders, receiver=receiver,
                                                query_heads=chosen, head_layout=(heads, 7, dimension)), "GQA operands")

    def inexact_control(q_arg, k_arg, value_arg):
        result = generated_flash(q_arg, k_arg, value_arg)
        if value_arg is not v:
            result[:, 0, 0, 0] += 1
        return result

    reject(lambda: cut(chosen, same_value=True, read=inexact_control), "same-value replay changed")


def verify_signed_zeros():
    stock = torch.full((1, 4, 4, 4), -0., dtype=torch.bfloat16)
    replay = torch.zeros_like(stock)
    assert torch.equal(stock, replay) and not same_words(stock, replay)
    result = splice_query_heads(stock, replay, 2, (1,))
    assert same_words(result[:, :2], stock[:, :2])
    assert same_words(result[:, 2:, 1], replay[:, 2:, 1])
    assert same_words(result[:, 2:, [0, 2, 3]], stock[:, 2:, [0, 2, 3]])


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        verify_architecture()
        verify_signed_zeros()
    print("Generated native-shape BF16 GQA query slots, siblings, prefix, zero arms, and O parity passed.")
