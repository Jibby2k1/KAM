"""Invented CPU checks for two passive native source-bank prefixes."""

from contextlib import nullcontext
import unittest

import torch
from torch import nn

from capture_native_endpoints import (
    CUT_LAYER, capture_native_endpoints, project_engineering_case,
)
from fixture_component_case import invented
from fixture_source_components import ToyCausalAdapter
from source_components import SourceComponentExchange, recombine_worlds
from span_exchange import HOSTS, require, same_words, select_rows


ENGINEERING = {"role": "engineering", "articles": 16, "model_run": False, "outcomes_read": False}


class Layer(nn.Module):
    def __init__(self, pair=False):
        super().__init__()
        self.pair = pair
        self.calls = 0

    def forward(self, hidden):
        self.calls += 1
        return (hidden, "untouched-tuple-tail") if self.pair else hidden


class Backbone(nn.Module):
    def __init__(self, tuple_boundary):
        super().__init__()
        self.embed_tokens = nn.Embedding(64, 8, dtype=torch.bfloat16)
        self.layers = nn.ModuleList(Layer(index == CUT_LAYER and tuple_boundary) for index in range(17))
        self.inputs = []
        self.mode = "normal"

    def forward(self, input_ids, attention_mask, position_ids, past_key_values, use_cache):
        require(not use_cache and past_key_values is None and attention_mask.dtype == torch.bool
                and attention_mask.shape == input_ids.shape and bool(attention_mask.all())
                and position_ids.dtype == torch.int64
                and torch.equal(position_ids[0], torch.arange(input_ids.shape[1])), "unregistered input")
        self.inputs.append(input_ids.tolist()[0])
        if self.mode == "early-return":
            return None
        vec = self.embed_tokens(input_ids)
        hidden = vec + vec.cumsum(dim=1) / 5
        for i, layer in enumerate(self.layers):
            if self.mode == "missing-boundary" and i == CUT_LAYER:
                continue
            output = layer(hidden)
            hidden = output[0] if isinstance(output, tuple) else output
        return hidden


class Model(nn.Module):
    def __init__(self, tuple_boundary):
        super().__init__()
        self.model = Backbone(tuple_boundary)

    @property
    def lm_head(self):
        raise AssertionError("Answer head must not even be accessed")

    def forward(self, *_args, **_kw):
        raise AssertionError("No model-level scoring forward is authorized")


class Stack:
    def __init__(self, model, adapter):
        self.active = True
        self.modules = [None, adapter]
        self.mask = None
        self.context_count = 0
        self.cut = model.model.layers[CUT_LAYER]
        self.attachment = self.cut.register_forward_hook(self.attach)

    def attach(self, _module, _args, output):
        if isinstance(output, tuple):
            return self.modules[1](output[0]), *output[1:]
        return self.modules[1](output)

    def reset(self):
        self.mask = None

    def context(self, mask, cache):
        assert mask.dtype == torch.bool and mask.all() and not cache
        self.mask = mask
        self.context_count += 1


def toy(tuple_boundary=False, strided=False, write_dtype=torch.bfloat16):
    torch.manual_seed(1982)
    model = Model(tuple_boundary).eval()
    return model, Stack(model, ToyCausalAdapter(8, write_dtype, strided).eval())


def recombine_reference(model, stack, inputs):
    states = {}
    core = model.model
    for name, prompt in zip(HOSTS, inputs.input_by_host, strict=True):
        t = torch.tensor([prompt], dtype=torch.long)
        mask = torch.ones_like(t, dtype=torch.bool)
        where = mask.long().cumsum(-1)-1
        exchange = SourceComponentExchange(stack.modules[1], inputs.positions, 8)
        with torch.inference_mode(), exchange.installed(len(prompt)):
            core(input_ids=t, attention_mask=mask, position_ids=where, past_key_values=None, use_cache=False)
        states[name] = exchange.last
    return recombine_worlds(states)


class CaptureFixture(unittest.TestCase):
    def no_temporary_hooks(self, model, stack):
        core, adapter = model.model, stack.modules[1]
        self.assertEqual(set(core.layers[CUT_LAYER]._forward_hooks.keys()), {stack.attachment.id})
        self.assertFalse(core.layers[CUT_LAYER + 1]._forward_pre_hooks)
        for module in (core.embed_tokens, adapter, adapter.qkv, adapter.up):
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)
        self.assertIsNone(stack.mask)

    def test_two_exact_native_prefixes_and_all_isolated_corners(self):
        for pair, strided, dtype in ((False, False, torch.bfloat16), (True, True, torch.float32)):
            with self.subTest(tuple_boundary=pair, strided=strided, up_dtype=dtype):
                model, stack = toy(pair, strided, dtype)
                case = invented([19, 3, 10])
                record = project_engineering_case(case, ENGINEERING, ordinal=0)
                result = capture_native_endpoints(model, stack, nullcontext, record, device="cpu", hidden=8)
                actual_prefixes = [case.row["views"][name] + [19, 3] for name in HOSTS]
                self.assertEqual(model.model.inputs, actual_prefixes)
                self.assertEqual(stack.context_count, 2)
                self.assertEqual(model.model.layers[15].calls, 2)
                self.assertEqual(model.model.layers[16].calls, 0)
                self.assertEqual(result.checks, {"stock_boundary_forwards": 2, "edited_forwards": 0,
                                                "answer_head_calls": 0, "downstream_blocks_executed": 0,
                                                "same_host_diagonals_bitwise": True, "cpu_device_corners_bitwise": True,
                                                "unaltered_native_input_shape_and_words": True})
                self.no_temporary_hooks(model, stack)
                reference = recombine_reference(model, stack, record)
                for group in ("W", "C"):
                    locations, indices = case.positions.within(group)
                    for host, expected in (("removed", ("RR", "SR", "RS")), ("sham", ("SS", "RS", "SR"))):
                        bank = result.banks[group][host]
                        for field, corner in zip(("stock", "x", "u"), expected, strict=True):
                            self.assertEqual(bank[field].shape, (len(locations), 8))
                            self.assertTrue(same_words(bank[field], select_rows(reference[corner], indices).squeeze(0)))

    def test_no_confirmation_admission_or_direct_case_call(self):
        model, stack = toy()
        case = invented([19])
        with self.assertRaisesRegex(ValueError, "engineering materialization"):
            project_engineering_case(case, {**ENGINEERING, "role": "confirmation", "articles": 96}, ordinal=0)
        with self.assertRaisesRegex(ValueError, "two admitted engineering"):
            capture_native_endpoints(model, stack, nullcontext, case, device="cpu", hidden=8)
        self.assertEqual(model.model.inputs, [])

    def test_missing_or_wrong_boundary_stops_and_detaches(self):
        for mode, reason in (("early-return", "returned without"), ("missing-boundary", "block 17")):
            model, stack = toy()
            record = project_engineering_case(invented([19]), ENGINEERING, ordinal=0)
            model.model.mode = mode
            with self.assertRaisesRegex(ValueError, reason):
                capture_native_endpoints(model, stack, nullcontext, record, device="cpu", hidden=8)
            self.no_temporary_hooks(model, stack)
            self.assertEqual(model.model.layers[16].calls, 0)
        model, stack = toy()
        record = project_engineering_case(invented([19]), ENGINEERING, ordinal=0)
        stack.modules[1].break_add = True
        with self.assertRaisesRegex(ValueError, "native output failed exact BF16 cast/add"):
            capture_native_endpoints(model, stack, nullcontext, record, device="cpu", hidden=8)
        self.no_temporary_hooks(model, stack)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
