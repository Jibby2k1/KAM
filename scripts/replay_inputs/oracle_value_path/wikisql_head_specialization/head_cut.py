"""Splice one native evidence-zero read into chosen query-head slots before O."""

import torch

from edge_read import ordered_indices, same_words, zero_senders


LLAMA_HEAD_LAYOUT = (32, 8, 128)


def _indices(values, bound):
    if type(values) is not tuple or any(type(value) is not int for value in values):
        raise ValueError("positions must be an ordered tuple of integer coordinates")
    if values:
        ordered_indices(values, bound)


def _native_layout(words):
    return words.ndim == 4 and words.numel() and words.stride(-1) == 1


def _same_layout(left, right):
    return (right.shape == left.shape and right.stride() == left.stride()
            and right.dtype == left.dtype and right.device == left.device)


def splice_query_heads(stock, replay, receiver, query_heads):
    """Keep stock outside the suffix × selected-query-head rectangle in [B,T,Hq,D]."""
    if (not _native_layout(stock) or not _same_layout(stock, replay)
            or type(receiver) is not int or not 0 < receiver < stock.shape[1]):
        raise ValueError("incompatible native reads or out-of-bounds receiver suffix")
    heads = stock.shape[2]
    _indices(query_heads, heads)
    if not query_heads:
        return stock

    selected = torch.tensor(query_heads, device=stock.device)
    issued = stock.clone(memory_format=torch.preserve_format)
    if not _same_layout(stock, issued):
        raise ValueError("query-head splice would change the native pre-O layout")
    donor = replay[:, receiver:].index_select(2, selected)
    issued[:, receiver:].index_copy_(2, selected, donor)
    if (not same_words(stock[:, :receiver], issued[:, :receiver])
            or not same_words(issued[:, receiver:].index_select(2, selected), donor)):
        raise RuntimeError("the query-head splice changed prefix words or failed to issue the native donor words")
    siblings = sorted(set(range(heads)).difference(query_heads))
    if siblings:
        untouched = torch.tensor(siblings, device=stock.device)
        if not same_words(issued[:, receiver:].index_select(2, untouched),
                          stock[:, receiver:].index_select(2, untouched)):
            raise RuntimeError("a nontarget query head changed")
    return issued


def selective_evidence_deletion(read, q, k, v, *, senders, receiver, query_heads,
                                head_layout=LLAMA_HEAD_LAYOUT, same_value=False):
    """Replay full stock and sender-zero GQA, then select query slots for the native O input.

    The caller binds the original causal attention implementation, scaling and
    other native arguments in `read(q, k, values)`. It consumes the returned
    [B,T,Hq,D] words through its original full-shape O projection once.
    """
    if (type(head_layout) is not tuple or len(head_layout) != 3
            or any(type(size) is not int or size < 1 for size in head_layout) or type(same_value) is not bool):
        raise ValueError("invalid native GQA head layout or control mode")
    heads, kv_heads, dimension = head_layout
    if (not callable(read) or heads % kv_heads or not all(map(_native_layout, (q, k, v)))
            or not q.dtype == k.dtype == v.dtype == torch.bfloat16 or not q.device == k.device == v.device):
        raise ValueError("expected whole native BF16 GQA operands")
    batch, _, width, _ = q.shape
    if (q.shape != (batch, heads, width, dimension) or k.shape != (batch, kv_heads, width, dimension)
            or v.shape != k.shape):
        raise ValueError("input operands changed the registered query-head or shared-value layout")
    if type(receiver) is not int or not 0 < receiver < width:
        raise ValueError("receiver suffix must start at an interior token")
    _indices(senders, receiver)
    _indices(query_heads, heads)

    def native_read(values):
        result = read(q, k, values)
        if (not isinstance(result, torch.Tensor) or result.shape != (batch, width, heads, dimension)
                or result.dtype != q.dtype or result.device != q.device or not _native_layout(result)):
            raise ValueError("native GQA must return unweighted [B,T,Hq,D] BF16 words")
        return result

    stock = native_read(v)
    mode = "native"
    issued = stock
    if same_value:
        identical = v.clone(memory_format=torch.preserve_format)
        if not _same_layout(v, identical) or not same_words(v, identical):
            raise ValueError("same-value control changed native V layout or words")
        replay = native_read(identical)
        if not _same_layout(stock, replay) or not same_words(stock, replay):
            raise ValueError("same-value replay changed native GQA words")
        issued = splice_query_heads(stock, replay, receiver, query_heads)
        mode = "same_value"
    elif query_heads and senders:
        replay = native_read(zero_senders(v, senders))
        issued = splice_query_heads(stock, replay, receiver, query_heads)
        mode = "cut"
    return issued, {
        "action": mode,
        "query_head_count": len(query_heads),
        "receiver_count": width - receiver,
        "unregistered_receiver_words_exact": True,
        "unselected_query_head_words_exact": True,
    }
