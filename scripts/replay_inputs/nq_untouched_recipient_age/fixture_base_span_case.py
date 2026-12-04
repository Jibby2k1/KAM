"""Invented CPU decoder and protected non-hidden tuple objects only."""
from collections import namedtuple
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

import run_base_span_case as base
from run_source_span import Case, native_case as archived_span
from run_upstream_stock import NativeLikelihood, answer_likelihood
from span_exchange import CUTS, HOSTS, SETS, SourcePositions, same_words


class ToyBlock(nn.Module):
    def __init__(self, layout):
        super().__init__()
        self.layout = layout
        self.calls = 0
        self.last = None
        self.switch = None
        self.tail = {"untouched": object()}
        self.opaque = object()

    def forward(self, state):
        self.calls += 1
        result = state + state.cumsum(dim=1) / 8
        # Preserve a genuine noncontiguous decoder output layout.
        shape = (1, result.shape[-1], result.shape[1] + 1)
        hidden = result.new_empty(shape).transpose(1, 2)[:, 1:].copy_(result)
        kind = self.layout if self.switch is None or self.calls < self.switch else "tuple"
        if kind == "tensor":
            self.last = hidden
        elif kind == "tuple":
            self.last = (hidden, self.tail, self.opaque)
        elif kind == "singleton":
            self.last = (hidden,)
        elif kind == "namedtuple":
            self.last = namedtuple("Unsupported", "hidden extra")(hidden, self.tail)
        else:
            self.last = [hidden, self.tail]
        return self.last


class ToyBackbone(nn.Module):
    def __init__(self, block, hidden, vocab):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden, dtype=torch.bfloat16)
        self.layers = nn.ModuleList([block if i == base.BLOCK else nn.Identity() for i in range(32)])
        self.boundary = block
        self.events = []
        self.leak = False

    def forward(self, *, input_ids, attention_mask, position_ids, past_key_values, use_cache):
        assert attention_mask.all() and not use_cache and past_key_values is None
        assert torch.equal(position_ids, torch.arange(input_ids.shape[1])[None])
        x = self.embed_tokens(input_ids)
        x = x + x.cumsum(dim=1) / 5
        if self.leak:
            x = x + x[:, -1:, :]
        for layer in self.layers:
            if layer is not self.boundary:
                x = layer(x)
                continue
            output = layer(x)
            original = layer.last
            if isinstance(output, (tuple, list)):
                assert type(output) is type(original)
                assert all(right is left for left, right in zip(original[1:], output[1:], strict=True))
                x = output[0]
                native_x = original[0]
            else:
                x = output
                native_x = original
            self.events.append((output is original, same_words(x, native_x), tuple(x.stride()), x.storage_offset()))
        return SimpleNamespace(last_hidden_state=x + x.cumsum(dim=1) / 7, past_key_values=None)


class ToyModel(nn.Module):
    def __init__(self, abi):
        super().__init__()
        vocab, hidden = 64, 8
        self.model = ToyBackbone(ToyBlock(abi), hidden, vocab)
        self.lm_head = nn.Linear(hidden, vocab, bias=False, dtype=torch.bfloat16)
        self.config = SimpleNamespace(vocab_size=vocab, num_hidden_layers=32)


class UntouchedStack:
    def __init__(self, model, seed, name):
        assert name == "pretrained"
        self.handles = []
        self.modules = []
        self.active = False
        self.closed = False

    def close(self):
        self.closed = True

    def reset(self):
        pass

    def context(self, mask, use_cache):
        assert mask.all() and not use_cache and not self.active and not self.closed


def toy(abi):
    torch.manual_seed(117)
    model = ToyModel(abi).eval()
    return model, UntouchedStack(model, 0, "pretrained")


def article(target):
    positions = SourcePositions((2, 6), (4, 8), 10)
    intact = list(range(1, 14))
    removed, sham = intact.copy(), intact.copy()
    removed[2], removed[6] = 23, 29
    sham[4], sham[8] = 23, 29
    return Case({"id": "c"*64, "receiver": positions.before, "prompt_width": len(intact), "target": target,
                 "views": {"intact": intact, "removed": removed, "sham": sham}}, positions)


def replay(model, stack, case, ordinal=0, canary=False, score=None):
    if score is None:
        return base.native_case(model, stack, nullcontext, case, ordinal, canary=canary, device="cpu", hidden=8)
    return base.run_case(case, ordinal, embedding=model.model.embed_tokens, block=model.model.layers[base.BLOCK],
                         hidden=8, score=score, canary=canary)


class BaseFixture(unittest.TestCase):
    def detached(self, model):
        for module in (model.model.embed_tokens, *model.model.layers):
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)

    def test_tensor_tuple_and_singleton_match_and_preserve_nonhidden_objects(self):
        case = article([19, 5, 0])
        records = []
        for kind, count in (("tensor", None), ("tuple", 3), ("singleton", 1)):
            with self.subTest(kind=kind):
                model, stack = toy(kind)
                result = replay(model, stack, case, ordinal=7)
                records.append(result.record)
                self.assertEqual(set(result.record), {"id", "stock", "cuts"})
                self.assertEqual(result.controls["native_forwards"], 16)
                self.assertEqual(result.controls["embedding_union_opposite_full_embedding_and_likelihood_word_checks"], 2)
                want = "tensor" if kind == "tensor" else "tuple"
                tail_types = ["builtins.dict", "builtins.object"] if kind == "tuple" else []
                self.assertEqual(result.controls["native_block_output"],
                                 {"kind": want, "tuple_length": count, "tuple_tail_types": tail_types})
                events = model.model.events
                self.assertEqual(len(events), 16)
                self.assertEqual(sum(not same_object for same_object, *_ in events), 6)
                self.assertTrue(all(not same_object or same_hidden for same_object, same_hidden, *_ in events))
                self.assertTrue(all(offset != 0 for _, _, _, offset in events))
                self.detached(model)
        self.assertEqual(records[0], records[1])
        self.assertEqual(records[1], records[2])

    def test_plain_tensor_exactly_matches_original_source_span_record(self):
        case = article([19, 5])
        model, stack = toy("tensor")
        old_stack = SimpleNamespace(context=stack.context, reset=stack.reset, modules=[None, model.model.layers[base.BLOCK]])
        prior = {host: answer_likelihood(model, old_stack, case.row["views"][host], case.row["target"], nullcontext,
                                         device="cpu").summaries() for host in HOSTS}
        expected = archived_span(model, old_stack, nullcontext, case, 5, prior, canary=True, device="cpu", hidden=8)
        observed = replay(model, stack, case, ordinal=5, canary=True)
        self.assertEqual(observed.record, expected)
        self.assertEqual(observed.controls["native_forwards"], 24)
        self.assertEqual(observed.controls["self_union_likelihood_word_checks"], 4)
        self.assertEqual(observed.controls["same_width_future_bank_checks"], 2)
        for cut in CUTS:
            for host in HOSTS:
                self.assertEqual(set(observed.record["cuts"][cut][host]), set(SETS))
        self.detached(model)

    def test_single_target_future_tail_and_future_leak_rejection(self):
        case = article([19])
        model, stack = toy("tuple")
        result = replay(model, stack, case, canary=True)
        self.assertEqual(result.controls["native_forwards"], 24)
        self.assertEqual(result.controls["same_width_future_bank_checks"], 2)
        model.model.leak = True
        with self.assertRaisesRegex(ValueError, "future answer perturbation altered"):
            replay(model, stack, case, canary=True)
        self.detached(model)

    def test_unsupported_and_changing_runtime_output_fail_closed(self):
        case = article([7, 5])
        for kind in ("list", "namedtuple"):
            with self.subTest(kind=kind):
                model, stack = toy(kind)
                with self.assertRaisesRegex(ValueError, "unsupported native decoder-block output"):
                    replay(model, stack, case)
                self.detached(model)
        model, stack = toy("tensor")
        model.model.boundary.switch = 4
        with self.assertRaisesRegex(ValueError, "output structure changed within"):
            replay(model, stack, case)
        self.detached(model)

    def test_unhooked_self_and_embedding_union_likelihood_must_be_exact(self):
        for failure_at, canary, message in ((2, False, "unhooked and passive"), (5, True, "actual native self-union"),
                                            (7, False, "embedding union did not reproduce")):
            with self.subTest(failure_at=failure_at):
                model, stack = toy("tuple")
                case = article([7, 5])
                calls = []

                def score(prompt, target):
                    calls.append((prompt, target))
                    truth = answer_likelihood(model, stack, prompt, target, nullcontext, device="cpu")
                    if len(calls) == failure_at:
                        corrupt = truth.words.clone()
                        corrupt[0] -= 0.25
                        return NativeLikelihood(corrupt)
                    return truth

                with self.assertRaisesRegex(ValueError, message):
                    replay(model, stack, case, canary=canary, score=score)
                self.assertEqual(len(calls), failure_at)
                self.detached(model)

    def test_module_free_stack_initialization_and_prohibited_existing_hooks(self):
        model, stack = toy("tensor")
        archived = ModuleType("kam_live_token_factorial")
        archived.LiveTokenStack = UntouchedStack
        with patch.dict(sys.modules, {"kam_live_token_factorial": archived}):
            with base.untouched_stack(model) as fresh_stack:
                self.assertFalse(fresh_stack.active)
                self.assertFalse(fresh_stack.handles)
                self.assertFalse(fresh_stack.modules)
            self.assertTrue(fresh_stack.closed)
        external = model.model.layers[2].register_forward_hook(lambda *_: None)
        try:
            with self.assertRaisesRegex(ValueError, "pre-existing embedding or decoder hooks"):
                replay(model, stack, article([18, 9]))
        finally:
            external.remove()
        stack.active = True
        with self.assertRaisesRegex(ValueError, "contains active adapters"):
            replay(model, stack, article([18, 9]))
        self.detached(model)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
