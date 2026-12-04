"""Invented-input tests for block-16 matched-dose source scoring."""

from contextlib import contextmanager, nullcontext
from copy import deepcopy
import json
import math
import unittest
from unittest.mock import patch

import torch

from cube_hooks import represented_add
from fixture_component_case import invented, toy
from run_upstream_stock import NativeLikelihood, answer_likelihood
from span_exchange import HOSTS, same_outside, same_words

import run_matched_dose_case as dose


@torch.inference_mode()
def endpoints(model, stack, case):
    """Independently obtain toy full residuals and selected source words."""
    adapter = stack.modules[1]
    stocks, xs, us, routes = {}, {}, {}, {}
    for host in HOSTS:
        ids = torch.tensor([case.row["views"][host] + case.row["target"][:-1]], dtype=torch.long)
        embedding = model.model.embed_tokens(ids)
        xs[host] = embedding + embedding.cumsum(dim=1) / 5
        writes = []
        observer = adapter.up.register_forward_hook(lambda _m, _a, value: writes.append(value.clone()))
        try:
            stocks[host] = adapter(xs[host])
        finally:
            observer.remove()
        assert len(writes) == 1
        us[host] = writes[0]
        routes[host] = adapter.route
    matched = {}
    for group in dose.GROUPS:
        where = list(case.positions.within(group)[0])
        matched[group] = {}
        for host, opposite in zip(HOSTS, HOSTS[::-1], strict=True):
            matched[group][host] = {
                "stock": stocks[host][0, where].clone(),
                "x": represented_add(xs[opposite][0, where], us[host][0, where]),
                "u": represented_add(xs[host][0, where], us[opposite][0, where]),
            }
    return matched, stocks, routes


def targets(banks):
    minimum = min(float(torch.linalg.vector_norm((entries[component].double() - entries["stock"].double())))
                  / math.sqrt(len(entries["stock"])) for groups in banks.values() for entries in groups.values()
                  for component in dose.DIRECTIONS)
    return {"low": .375 * minimum, "high": .75 * minimum}


def run_case(model, stack, case, target, expected, *, canary=False, score=None):
    if score is None:
        return dose.native_case(model, stack, nullcontext, case, 7, target, expected_banks=expected,
                                canary=canary, device="cpu", hidden=8)
    return dose.run_case(case, 7, target, embedding=model.model.embed_tokens, adapter=stack.modules[1],
                         hidden=8, score=score, expected_banks=expected, canary=canary)


class TestMatchedDose(unittest.TestCase):
    def assert_detached(self, model, stack):
        adapter = stack.modules[1]
        for module in (model.model.embed_tokens, adapter, adapter.qkv, adapter.up):
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)

    def test_two_bank_geometry_and_full_native_score(self):
        for up_dtype, strided, target_words in ((torch.bfloat16, False, [19, 3]),
                                                (torch.float32, True, [21, 4, 6])):
            with self.subTest(up_dtype=up_dtype, strided=strided):
                model, stack = toy(up_dtype, strided)
                case = invented(target_words)
                banks, stock, routes = endpoints(model, stack, case)
                common = targets(banks)
                planned = dose._solve(banks, common)
                original = dose.SpanExchange.installed
                edits = []
                when_run = iter(zip(HOSTS, ["union"] * 2, strict=True))
                rotated = dose.EDIT_ORDER[7:] + dose.EDIT_ORDER[:7]
                cases = iter([(host, group) for host, group in when_run]
                             + [(host, group) for group, host, _direction, _dose in rotated])

                @contextmanager
                def inspect_exchange(spans, *args, **kwargs):
                    with original(spans, *args, **kwargs):
                        handle = None
                        if kwargs.get("cut") == "post_block16":
                            host, group = next(cases)
                            self.assertEqual(kwargs["group"], group)

                            def inspect(_module, _args, output):
                                positions, _ = spans.positions.within(group)
                                self.assertTrue(same_outside(stock[host], output, positions))
                                self.assertTrue(all(same_words(a, b) for a, b in
                                                    zip(routes[host], stack.modules[1].route, strict=True)))
                                edits.append((host, group, output[0, list(positions)].clone()))

                            handle = stack.modules[1].register_forward_hook(inspect)
                        try:
                            yield
                        finally:
                            if handle is not None:
                                handle.remove()

                with patch.object(dose.SpanExchange, "installed", inspect_exchange):
                    result = run_case(model, stack, case, common, banks, canary=True)
                self.assertEqual(result["controls"], {"native_forwards": 22, "passive_stock_forwards": 2,
                                                       "edited_source_forwards": 16, "unhooked_stock_exact_checks": 2,
                                                       "post_block_union_self_word_checks": 2,
                                                       "cpu_native_crossed_words_exact": True,
                                                       "dose_preflight_replayed_exact": True})
                self.assertEqual(len(edits), 18)
                for host, name, words in edits[:2]:
                    self.assertEqual(name, "union")
                    self.assertTrue(same_words(words, stock[host][0, list(case.positions.union)]))
                for cell, (got_host, got_group, words) in zip(rotated, edits[2:], strict=True):
                    group, host, direction, scale = cell
                    self.assertEqual((got_host, got_group), (host, group))
                    self.assertTrue(same_words(planned[cell].words, words))
                    recorded = result["matched"][group][host][direction][scale]
                    info = recorded["physical"]
                    self.assertEqual(info["target_rms"], common[scale])
                    self.assertEqual(info["denominator"], 262144)
                    self.assertTrue(info["unchanged_rows_exact"] and info["host_pipeline_exact"])
                    self.assertGreaterEqual(info["cosine_to_full_ray"], .95)
                    self.assertLessEqual(info["relative_error"], .075)
                    self.assertGreater(info["changed_rows"], 0)
                    expected = answer_likelihood(model, stack, case.row["views"][host], case.row["target"],
                                                 nullcontext, device="cpu").summaries()
                    self.assertEqual(result["stock"][host], expected)
                    self.assertEqual(set(recorded["score"]), {"mean", "first", "summed"})
                # Exercise output conversion without retaining answer sequences, activations or banks.
                encoded = json.dumps(result, allow_nan=False)
                self.assertNotIn('"target"', encoded)
                self.assertNotIn('"expected_banks"', encoded)
                self.assert_detached(model, stack)

    def test_frozen_bank_and_bad_common_target_are_rejected(self):
        model, stack = toy()
        case = invented([19, 3])
        banks, _, _ = endpoints(model, stack, case)
        common = targets(banks)
        changed = deepcopy(banks)
        changed["W"]["removed"]["x"][0, 0] += .03125
        calls = []

        def scored(prompt, target):
            calls.append((prompt, target))
            return answer_likelihood(model, stack, prompt, target, nullcontext, device="cpu")

        with self.assertRaisesRegex(ValueError, "exactly replay all"):
            run_case(model, stack, case, common, changed, score=scored)
        self.assertEqual(len(calls), 2)
        self.assert_detached(model, stack)
        with self.assertRaisesRegex(ValueError, "precommitted common"):
            run_case(model, stack, case, {"low": common["low"], "high": .75}, banks, score=scored)
        self.assertEqual(len(calls), 2)
        with self.assertRaisesRegex(ValueError, "physical screen"):
            run_case(model, stack, case, {"low": 1e-12, "high": 2e-12}, banks, score=scored)
        self.assertEqual(len(calls), 2)
        with self.assertRaisesRegex(ValueError, "prior endpoint-bank replay"):
            run_case(model, stack, case, common, None)
        self.assert_detached(model, stack)

    def test_exact_self_and_hook_cleanup_fail_closed(self):
        model, stack = toy()
        case = invented([19, 3])
        banks, _, _ = endpoints(model, stack, case)
        common = targets(banks)
        calls = []

        def tamper(prompt, target):
            calls.append(None)
            result = answer_likelihood(model, stack, prompt, target, nullcontext, device="cpu")
            return NativeLikelihood(result.words - .01) if len(calls) == 3 else result

        with self.assertRaisesRegex(ValueError, "self-copy"):
            run_case(model, stack, case, common, banks, score=tamper)
        self.assertEqual(len(calls), 3)
        self.assert_detached(model, stack)
        stack.modules[1].break_add = True
        with self.assertRaisesRegex(ValueError, "exact BF16 cast/add"):
            run_case(model, stack, case, common, banks)
        self.assert_detached(model, stack)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
