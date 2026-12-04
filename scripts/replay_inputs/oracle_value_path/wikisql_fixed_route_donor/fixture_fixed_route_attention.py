"""Generated CPU grouped-query and output-projection tests for the fixed route."""

from contextlib import contextmanager
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import fixed_route_attention as fixed


HEADS, KV, DIMENSION, WIDTH = 4, 2, 4, 9
SHAPE = (HEADS, KV, DIMENSION)
LAYER_RANGE = range(8, 16)
ACTIVE = tuple(LAYER_RANGE)
MODEL_LAYERS = (*ACTIVE, 16)
RECEIVER = 6
SENDER = (1, 3)
CASE = {"id": "invented", "width": WIDTH, "receiver": RECEIVER, "evidence": SENDER}


def words(left, right):
    assert fixed.same_words(left, right)


def reject(run, message, error_class=ValueError):
    try:
        run()
    except error_class as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError("an invalid fixed-route invocation succeeded")


def native(module, q, k, v, mask, *, dropout, scaling, **kwargs):
    assert module.is_causal and mask is None and not dropout and not kwargs
    result = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scaling, enable_gqa=True)
    return result.transpose(1, 2).contiguous(), None


class DummyDispatch:
    def __init__(self, model):
        self.original = native
        self.hooked = False

    @contextmanager
    def installed(self):
        assert not self.hooked
        self.hooked = True
        try:
            yield
        finally:
            self.hooked = False


class Attention(torch.nn.Module):
    def __init__(self, layer, generator):
        super().__init__()
        self.layer_idx, self.is_causal = layer, True
        self.o_proj = torch.nn.Linear(HEADS * DIMENSION, HEADS * DIMENSION, bias=False, dtype=torch.bfloat16)
        self.o_proj.weight.copy_(torch.randn(self.o_proj.weight.shape, generator=generator) * .1)
        self.inputs = tuple((torch.randn(h * DIMENSION, HEADS * DIMENSION, generator=generator) * .27).bfloat16()
                            for h in (HEADS, KV, KV))

    def operands(self, hidden):
        return tuple(F.linear(hidden, weight).reshape(2, WIDTH, -1, DIMENSION).transpose(1, 2) for weight in self.inputs)


def model_fixture():
    generator = torch.Generator().manual_seed(805919)
    layers = {layer: SimpleNamespace(self_attn=Attention(layer, generator)) for layer in MODEL_LAYERS}
    model = SimpleNamespace(model=SimpleNamespace(layers=layers))
    start = torch.randn(1, WIDTH, HEADS * DIMENSION, generator=generator).bfloat16()
    first = start.repeat(2, 1, 1)
    first[1, RECEIVER:] += 2.
    changed = first.clone()
    changed[:, SENDER] += 1.
    return model, first, changed


def model_forward(model, input_values, hook=None, exchange=None):
    hidden, states = input_values, {}
    for layer in MODEL_LAYERS:
        attention = model.model.layers[layer].self_attn
        q, k, v = attention.operands(hidden)
        if hook is not None:
            output, _ = hook.forward(attention, q, k, v, None, scaling=.5)
        else:
            output, _ = native(attention, q, k, v, None, dropout=0., scaling=.5)
        output_projection = attention.o_proj(output.reshape(2, WIDTH, -1).contiguous())
        if exchange is not None and layer in ACTIVE:
            recipient, donor = exchange
            left, right = recipient.layers[layer - 8], donor.layers[layer - 8]
            query = torch.cat((q[:, :, :RECEIVER], left.query_suffix), dim=2).transpose(1, 2).contiguous().transpose(1, 2)
            values = v.clone()
            values[:, :, SENDER] = right.evidence_values
            alternative, _ = native(attention, query, left.keys, values, None, dropout=0., scaling=.5)
            alternative = attention.o_proj(alternative.reshape(2, WIDTH, -1).contiguous())
            output_projection = torch.cat((output_projection[:, :RECEIVER], alternative[:, RECEIVER:]), dim=1)
        states[layer] = output_projection
        hidden = (hidden.float() + output_projection.float()).mul(.93).bfloat16()
    return hidden, states


def check_sham():
    base = torch.tensor([[[1., 0, 0, 0], [0., 0, 0, 0], [1., 0, 0, 0], [1., 0, 0, 0]]], dtype=torch.float64)
    donor = torch.tensor([[[2., 1, 0, 0], [0., 1, 0, 0], [2., 0, 0, 0], [1., 0, 0, 0]]], dtype=torch.float64)
    controlled, counts = fixed.directional_sham(base, donor, layer=8, receiver=RECEIVER)
    true_delta, sham_delta = donor - base, controlled - base
    torch.testing.assert_close(fixed.row_norm(sham_delta), fixed.row_norm(true_delta), rtol=0, atol=1e-14)
    torch.testing.assert_close(fixed.row_norm(controlled), fixed.row_norm(donor), rtol=0, atol=1e-14)
    assert ((true_delta[0, 0] - base[0, 0]) * (sham_delta[0, 0] - base[0, 0])).sum().abs() < 1e-14
    assert (true_delta[0, 1] * sham_delta[0, 1]).sum().abs() < 1e-14
    words(controlled[:, 2:], donor[:, 2:])
    assert counts == {"nonzero_rows": 3, "zero_rows": 1, "parallel_rows": 1, "failed_rows": 0,
                      "executed_rows": 2, "rotatable_rows": 2, "dose_matched_rows": 3,
                      "result_norm_matched_rows": 3, "both_norms_matched_rows": 3}
    rounded, bf16 = fixed.directional_sham(base.bfloat16(), donor.bfloat16(), layer=8, receiver=RECEIVER)
    assert bf16 == counts and rounded.dtype == torch.bfloat16
    words(rounded, fixed.directional_sham(base.bfloat16(), donor.bfloat16(), layer=8, receiver=RECEIVER)[0])
    untouched, failure = fixed.directional_sham(base[:, :1, :2], donor[:, :1, :2], layer=8, receiver=RECEIVER)
    words(untouched, donor[:, :1, :2])
    assert failure["failed_rows"] == 1 and failure["executed_rows"] == 0
    invalid = donor.clone()
    invalid[..., 0] = torch.nan
    reject(lambda: fixed.directional_sham(base, invalid, layer=8, receiver=RECEIVER), "two finite")


def check_native():
    model, before, changed = model_fixture()
    hook = fixed.attention_type(DummyDispatch, head_layout=SHAPE)(model)
    native_stock, native_reads = model_forward(model, before)
    counters = {layer: 0 for layer in MODEL_LAYERS}

    def count(layer, *_args):
        counters[layer] += 1

    callbacks = [model.model.layers[layer].self_attn.o_proj.register_forward_hook(
        lambda *args, layer=layer: count(layer, *args)) for layer in MODEL_LAYERS]

    def capture(input_values, case=CASE):
        hook.start_capture(case)
        captured, _ = model_forward(model, input_values, hook)
        return hook.finish_capture(), captured

    def run(mode, recipient, donor, recipient_input=before):
        hook.start_exchange(CASE, recipient, donor, mode)
        result, writes = model_forward(model, recipient_input, hook)
        return result, writes, hook.finish_exchange()

    with hook.installed():
        recipient, stock = capture(before)
        donor, _ = capture(changed)
        words(stock, native_stock)
        assert len(donor.layers) == len(recipient.layers) == len(ACTIVE)
        for a, b in zip(recipient.layers, donor.layers, strict=True):
            assert a.query_suffix.shape == (2, HEADS, WIDTH - RECEIVER, DIMENSION)
            assert a.keys.shape == (2, KV, WIDTH, DIMENSION) and a.keys.stride(-1) == 1
            assert a.evidence_values.shape == (2, KV, len(SENDER), DIMENSION)
            words(a.evidence_values[0], a.evidence_values[1])
            assert not fixed.same_words(a.evidence_values, b.evidence_values)
        same, self_paths, self_audit = run(fixed.SELF, recipient, recipient)
        words(same, native_stock)
        assert set(self_audit) == set(ACTIVE) and all(row["self_exact"] for row in self_audit.values())
        for layer in MODEL_LAYERS:
            words(self_paths[layer], native_reads[layer])

        snapshot = dict(counters)
        swap, swap_writes, swap_audit = run(fixed.TRUE, recipient, donor)
        assert all(counters[layer] == count + 1 for layer, count in snapshot.items())
        sham, sham_writes, sham_audit = run(fixed.SHAM, recipient, donor)
        repeated, _, repeated_audit = run(fixed.SHAM, recipient, donor)
        words(sham, repeated)
        assert sham_audit == repeated_audit
        assert not fixed.same_words(swap[:, RECEIVER:], native_stock[:, RECEIVER:])
        assert not fixed.same_words(swap[:, RECEIVER:], sham[:, RECEIVER:])
        for layer in MODEL_LAYERS:
            for output in (swap_writes, sham_writes):
                words(output[layer][:, :RECEIVER], native_reads[layer][:, :RECEIVER])
        for layer in ACTIVE:
            assert swap_audit[layer]["outside_words_exact"] and swap_audit[layer]["recipient_values_exact"]
            assert sham_audit[layer]["receiver_rows"] == 2 * (WIDTH - RECEIVER)
            assert sham_audit[layer]["nonzero_rows"] == (sham_audit[layer]["parallel_rows"]
                    + sham_audit[layer]["failed_rows"] + sham_audit[layer]["executed_rows"])

    independent_swap, independent_writes = model_forward(model, before, exchange=(recipient, donor))
    words(swap, independent_swap)
    for layer in MODEL_LAYERS:
        words(swap_writes[layer], independent_writes[layer])

    with hook.installed():
        reject(lambda: hook.start_exchange(CASE | {"id": "other"}, recipient, donor, fixed.TRUE), "incompatible mode")
    with hook.installed():
        hook.start_exchange(CASE, recipient, donor, fixed.TRUE)
        reject(lambda: model_forward(model, changed, hook), "differs from causal stock recipient")
    with hook.installed():
        bad_order = before.clone()
        bad_order[1, SENDER[0]] += 1.
        reject(lambda: capture(bad_order), "depends on the later answer mirror")
    after, _ = model_forward(model, before)
    words(after, native_stock)
    for callback in callbacks:
        callback.remove()


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        check_sham()
        check_native()
    print("Generated BF16 grouped-query fixed-route swap, O-write parity, and directional controls passed.")
