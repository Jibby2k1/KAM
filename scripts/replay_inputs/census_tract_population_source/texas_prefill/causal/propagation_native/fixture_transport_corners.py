#!/usr/bin/env python3
"""Invented B1 decoder with an exact nonlinear forecast at both hybrid sites."""

from argparse import ArgumentParser
from contextlib import nullcontext
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from transport_corners import SITES, Transport, no_overlap, same_words


ROWS = ((2, 4), (4, 6), (6, 8), (8, 10))
PREFIX = (128009, 128006, 78191, 128007, 271, 16533, 25)
REST, MENU = 10, 12
HIDDEN = 4


def assert_raises(function, description):
    try:
        function()
    except ValueError as exc:
        assert description in str(exc), str(exc)
    else:
        raise AssertionError("expected fail-closed native mechanics")


class Earlier(nn.Module):
    def forward(self, hidden):
        return hidden.clone()


class Later(nn.Module):
    def __init__(self):
        super().__init__()
        self.tail = object()
        self.drift = False

    def forward(self, hidden):
        result = hidden.transpose(1, 2).contiguous().transpose(1, 2)
        first, second = hidden[0, 2, 0], hidden[0, 4, 0]
        result[0, -1, 0] = 2 * first + second
        result[0, MENU, 0] = first + 2 * second
        result[0, REST, 0] = first - second
        if self.drift:
            result[0, 1, 0] += 1
        return result, self.tail


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.block8, self.block16 = Earlier(), Later()
        self.skip_late = False
        self.seen = None

    def forward(self, *, input_ids, attention_mask, position_ids, past_key_values, use_cache):
        width = input_ids.shape[1]
        assert not use_cache and past_key_values is None
        assert attention_mask.dtype == torch.bool and attention_mask.all()
        assert position_ids.tolist() == [list(range(width))]
        hidden = torch.zeros((1, width, HIDDEN), dtype=torch.bfloat16)
        hidden[0, [2, 4], 0] = input_ids[0, [2, 4]].bfloat16()
        pre_late = self.block8(hidden)
        if self.skip_late:
            return SimpleNamespace(last_hidden_state=pre_late, past_key_values=None)
        state, tail = self.block16(pre_late)
        assert tail is self.block16.tail
        self.seen = state.clone()
        colon, menu, rest = state[0, [-1, MENU, REST], 0]
        # Keep noncontiguous words at the intervention, then model a contiguous final normalizer.
        output = state.contiguous().clone()
        output[0, -1] = torch.stack((colon + 2 * menu + rest + colon * menu, 2 * colon - menu, rest, colon * 0))
        return SimpleNamespace(last_hidden_state=output, past_key_values=None)


class Model(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.model = Decoder()
        self.lm_head = nn.Linear(HIDDEN, vocab, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            self.lm_head.weight[32:35, :3] = torch.eye(3, dtype=torch.bfloat16)


class Reader:
    def __init__(self, model, native):
        self.model, self.native, self.calls = model, native, 0
        self.saved_final = None

    def __call__(self, words):
        self.calls += 1
        return self.native.checked_logits(self.native.b1_last_logits(self.model, words, device="cpu",
                                                                      mixed_precision=nullcontext))

    def stock_with_final(self, transport, words):
        def take(_, inputs):
            assert len(inputs) == 1 and inputs[0].shape == (1, HIDDEN) and inputs[0].dtype == torch.bfloat16
            assert inputs[0].is_contiguous()
            self.saved_final = inputs[0].clone()

        handle = self.model.lm_head.register_forward_pre_hook(take)
        try:
            stock = transport.stock(self, words)
        finally:
            handle.remove()
        with torch.inference_mode():
            directly = self.model.lm_head(self.saved_final)[0].float()
        assert same_words(stock.logits, directly)
        return stock


def values(a, b):
    return (2 * a + b, a + 2 * b, a - b)


def expected(c, m, r):
    return (c + 2 * m + r + c * m, 2 * c - m, r)


def verify_corners(read, transport, host, donor, old_inputs, donor_inputs, slots):
    source = tuple(donor_inputs[i] if i in slots else old_inputs[i] for i in range(2))
    old, new = values(*old_inputs), values(*source)
    before = read.calls
    edited = transport.early(read, host, donor, slots)
    assert edited.source_geometry["changed_rows"] == len(slots)
    assert edited.source_geometry["outside_exact"] and edited.source_geometry["issued_exact"]
    assert transport.early_copy(read, host, edited)
    for site, index in zip(SITES, (0, 1), strict=True):
        calls = read.calls
        corners = transport.cross(read, host, edited, site)
        assert read.calls - calls == 2 and corners.native_copies_exact
        subset = tuple(new[j] if j == index else old[j] for j in range(3))
        other = tuple(old[j] if j == index else new[j] for j in range(3))
        wanted = {"00": expected(*old), "10": expected(*subset), "01": expected(*other), "11": expected(*new)}
        assert {name: tuple(logits[32:35].tolist()) for name, logits in corners.logits.items()} == wanted
        assert corners.logits["00"] is host.logits and corners.logits["11"] is edited.logits
        assert corners.late_geometry["singleton"]["row_count"] == 1
        assert corners.late_geometry["all_rows"]["row_count"] == transport.width
        assert corners.late_geometry["singleton"]["frobenius"] == abs(new[index] - old[index])
        stock, only, rest, edited_all = tuple(wanted[k][0] for k in ("00", "10", "01", "11"))
        assert edited_all - stock == (only - stock) + (rest - stock) + (edited_all - only - rest + stock)
    assert read.calls - before == 6
    return edited


def verify_width(width, native, error_checks=False):
    tokens_a = [128000] + [0] * (width - 1 - len(PREFIX)) + list(PREFIX)
    tokens_a[2], tokens_a[4] = 1, 2
    tokens_b = tokens_a.copy()
    tokens_b[2], tokens_b[4] = 3, 1
    model = Model(native.VOCABULARY).eval().requires_grad_(False)
    reader = Reader(model, native)
    transport = Transport(model.model.block8, model.model.block16, ROWS,
                          {SITES[0]: width - 1, SITES[1]: MENU}, HIDDEN)
    a, b = (reader.stock_with_final(transport, tokens) for tokens in (tokens_a, tokens_b))
    assert a.late.stride() == (width * HIDDEN, 1, width) and no_overlap(a.late)
    assert not no_overlap(torch.zeros(1).expand(1, width, HIDDEN))
    assert a.logits.shape == (native.VOCABULARY,)
    assert transport.stock_copy(reader, a) and transport.stock_copy(reader, b)
    for host, donor, old, new in ((a, b, (1, 2), (3, 1)), (b, a, (3, 1), (1, 2))):
        assert transport.early_self_copy(reader, host, (0,))
        for site in SITES:
            assert transport.late_site_self_copy(reader, host, site)
        for slots in ((0,), (1,), (0, 1)):
            edited = verify_corners(reader, transport, host, donor, old, new, slots)
        controls = transport.endpoint_canary(reader, host, edited)
        assert controls == {"plain_stock_exact": True, "full_stock_self_copy_exact": True,
                            "full_early_state_copy_exact": True, "vocabulary_words_per_read": native.VOCABULARY}

    zero_colon = tokens_a.copy()
    zero_colon[2], zero_colon[4] = 2, 0
    same_site = transport.stock(reader, zero_colon)
    quiet = verify_corners(reader, transport, a, same_site, (1, 2), (2, 0), (0, 1))
    info = transport.cross(reader, a, quiet, SITES[0])
    assert info.late_geometry["singleton"]["changed_rows"] == 0
    assert same_words(info.logits["00"], info.logits["10"]) and same_words(info.logits["11"], info.logits["01"])

    if not error_checks:
        return

    assert_raises(lambda: transport.early(reader, a, a, (0,)), "other isolated")
    assert_raises(lambda: transport.early(reader, a, b, (0, 2)), "lacks any paired input change")
    assert_raises(lambda: transport.cross(reader, a, edited, SITES[0]), "same recipient")
    assert_raises(lambda: transport.early_self_copy(reader, a, ([],)), "invalid early")
    wrong_suffix = tokens_a[:-1] + [0]
    assert_raises(lambda: transport.stock(reader, wrong_suffix), "exact Answer colon")
    off_table = tokens_b.copy()
    off_table[MENU] = 1
    foreign = transport.stock(reader, off_table)
    assert_raises(lambda: transport.early(reader, a, foreign, (0,)), "outside the fixed source table")
    model.model.block16.drift = True
    assert_raises(lambda: transport.stock_copy(reader, a), "late stock prefix")
    model.model.block16.drift = False
    model.model.skip_late = True
    assert_raises(lambda: transport.stock(reader, tokens_a), "did not observe its cut")
    model.model.skip_late = False
    invalid_reader = lambda words: reader(words) + 0.001
    assert_raises(lambda: transport.stock(invalid_reader, tokens_a), "BF16-promoted")
    assert not model.model.block8._forward_hooks and not model.model.block16._forward_hooks
    assert transport.stock_copy(reader, a)


def main():
    parser = ArgumentParser(__doc__)
    parser.add_argument("--native", type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("promoted_native", args.native)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    torch.set_num_threads(1)
    verify_width(22, native, error_checks=True)
    verify_width(25, native)
    print("invented Texas transport passed both widths, orientations and sites; four native corners, exact represented-source isolation, replay and cleanup")


if __name__ == "__main__":
    main()
