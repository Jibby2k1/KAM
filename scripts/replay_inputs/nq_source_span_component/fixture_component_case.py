"""Invented CPU adapter, stack and views for the complete per-case native schedule."""
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import unittest
from unittest.mock import patch

import torch

from fixture_source_components import ToyCausalAdapter
from fixture_source_span import GeneratedModel, GeneratedStack
import run_component_case as lane
from run_source_span import Case, native_case as prior_span_case
from run_upstream_stock import NativeLikelihood, answer_likelihood
from span_exchange import HOSTS, SETS, SourcePositions


def invented(target):
    # Interleaved W/C intervals exercise the nontrivial union indexing.
    position = SourcePositions((2, 6), (4, 7), 10)
    intact = list(range(1, 14))
    removed, sham = intact.copy(), intact.copy()
    removed[2], removed[6] = 23, 29
    sham[4], sham[7] = 23, 29
    row = {"id": "e"*64, "prompt_width": len(intact), "receiver": position.before, "target": target,
           "views": {"intact": intact, "sham": sham, "removed": removed}}
    return Case(row, position)


def toy(up_dtype=torch.bfloat16, strided=False):
    torch.manual_seed(131)
    adapter = ToyCausalAdapter(8, up_dtype, strided).eval()
    return GeneratedModel(adapter).eval(), GeneratedStack(adapter)


def original(model, stack, case):
    baseline = {host: answer_likelihood(model, stack, case.row["views"][host], case.row["target"], nullcontext,
                                         device="cpu").summaries() for host in HOSTS}
    return prior_span_case(model, stack, nullcontext, case, 0, baseline, canary=False, device="cpu", hidden=8)


def driver(model, stack, case, prior, *, engineering=False, canary=False, ordinal=0, score=None):
    if score is None:
        return lane.native_case(model, stack, nullcontext, case, ordinal, prior, engineering=engineering,
                                canary=canary, device="cpu", hidden=8)
    return lane.run_case(case, ordinal, embedding=model.model.embed_tokens, adapter=stack.modules[1], hidden=8,
                         score=score, prior=prior, engineering=engineering, canary=canary)


class Fixture(unittest.TestCase):
    def assert_detached(self, model, stack):
        adapter = stack.modules[1]
        for module in (model.model.embed_tokens, adapter, adapter.qkv, adapter.up):
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)

    def test_replays_exact_old_record_and_executes_all_real_unions_and_corners(self):
        for write_dtype, strided in ((torch.bfloat16, False), (torch.float32, True)):
            with self.subTest(write_dtype=write_dtype, strided=strided):
                model, stack = toy(write_dtype, strided)
                case = invented([19, 3])
                prior = original(model, stack, case)
                events = []
                original_installed = lane.SourceComponentExchange.installed

                @contextmanager
                def spy(observer, *args, **kwargs):
                    with original_installed(observer, *args, **kwargs):
                        yield observer
                    if kwargs.get("group"):
                        self_words = kwargs["reference"] is kwargs["x_donor"] is kwargs["u_donor"]
                        events.append((kwargs["group"], self_words, observer.audit.changed_outgoing_rows))

                with patch.object(lane.SourceComponentExchange, "installed", spy):
                    value = driver(model, stack, case, prior, ordinal=7)
                self.assertEqual(value["controls"]["native_forwards"], 24)
                self.assertEqual(value["controls"]["archived_full_post_block_summary_checks"], 6)
                self.assertEqual(value["controls"]["archived_embedding_union_summary_checks"], 2)
                self.assertEqual(value["controls"]["archived_stock_summary_checks"], 2)
                self.assertEqual(events[:2], [("union", True, 0)] * 2)
                self.assertEqual(len(events), 20)
                self.assertEqual([group for group, *_ in events[2:]], [group for group, *_ in lane.ORDER[7:] + lane.ORDER[:7]])
                for group in SETS:
                    for host in HOSTS:
                        cells = value["source_components"][group][host]
                        self.assertEqual(tuple(cells), lane.CORNERS)
                        self.assertEqual(cells[lane.HOST_CORNERS[host]], prior["stock"][host])
                        self.assertEqual(cells[lane.HOST_CORNERS[lane.OPPOSITE[host]]], prior["cuts"]["post_block16"][host][group]["score"])
                self.assert_detached(model, stack)

    def test_engineering_extremes_verify_future_words_with_one_or_many_targets(self):
        for target in ([4], [21, 0, 19]):
            with self.subTest(target=target):
                model, stack = toy()
                case = invented(target)
                result = driver(model, stack, case, None, engineering=True, canary=True)
                self.assertEqual(result["controls"]["native_forwards"], 30)
                self.assertEqual(result["controls"]["same_width_future_bank_checks"], 2)
                self.assertEqual(result["controls"]["archived_stock_summary_checks"], 0)
                self.assert_detached(model, stack)

    def test_edited_summary_drift_rejects_and_all_hooks_always_detach(self):
        model, stack, case = *toy(), invented([4, 31])
        reference = original(model, stack, case)
        wrong = deepcopy(reference)
        wrong["cuts"]["post_block16"]["removed"]["W"]["score"]["mean"] -= 0.001
        with self.assertRaisesRegex(ValueError, "whole post-block donor summary differs"):
            driver(model, stack, case, wrong)
        self.assert_detached(model, stack)
        self.assertEqual(driver(model, stack, case, reference)["controls"]["native_forwards"], 24)
        with self.assertRaisesRegex(ValueError, "confirmation requires"):
            driver(model, stack, case, None)
        with self.assertRaisesRegex(ValueError, "engineering role releases no"):
            driver(model, stack, case, reference, engineering=True)
        self.assert_detached(model, stack)

    def test_outcome_blind_CPU_native_guard_runs_before_any_interventions(self):
        model, stack, case = *toy(), invented([5, 6])
        reference = original(model, stack, case)
        calls, counts = [], []
        exact = lane.recombine_worlds

        def recombine(world):
            calls.append(world)
            corners = exact(world)
            if len(calls) == 2:
                corners["RS"] = corners["RS"].clone()
                corners["RS"][0, 0, 0] += 1.25
            return corners

        def score(prompt, target):
            counts.append((len(prompt), len(target)))
            return answer_likelihood(model, stack, prompt, target, nullcontext, device="cpu")

        with patch.object(lane, "recombine_worlds", recombine):
            with self.assertRaisesRegex(ValueError, "preflight CPU and native BF16"):
                driver(model, stack, case, reference, score=score)
        self.assertEqual(len(counts), 2)
        self.assert_detached(model, stack)

    def test_earlier_source_words_detect_invented_future_leakage(self):
        model, stack, case = *toy(), invented([5, 6])
        leaked = model.model
        original_forward = leaked.forward

        def bad_prefix(input_ids, **kwargs):
            handle = stack.modules[1].register_forward_pre_hook(
                lambda _module, args: (args[0] + input_ids[:, -1:].unsqueeze(-1).to(torch.bfloat16),), prepend=True)
            try:
                return original_forward(input_ids, **kwargs)
            finally:
                handle.remove()

        with patch.object(leaked, "forward", bad_prefix):
            with self.assertRaisesRegex(ValueError, "future answer edit changed the earlier"):
                driver(model, stack, case, None, engineering=True, canary=True)
        self.assert_detached(model, stack)

    def test_actual_union_controls_reject_full_likelihood_word_drift(self):
        for perturbed_call, message in ((3, "actual post-block union self-copy"), (4, "embedding union did not reproduce")):
            with self.subTest(perturbed_call=perturbed_call):
                model, stack, case = *toy(), invented([18, 9])
                reference = original(model, stack, case)
                counter = []

                def drift(prompt, target):
                    counter.append((prompt, target))
                    value = answer_likelihood(model, stack, prompt, target, nullcontext, device="cpu")
                    if len(counter) == perturbed_call:
                        changed = value.words.clone()
                        changed[0] -= 0.25
                        return NativeLikelihood(changed)
                    return value

                with self.assertRaisesRegex(ValueError, message):
                    driver(model, stack, case, reference, score=drift)
                self.assertEqual(len(counter), perturbed_call)
                self.assert_detached(model, stack)

    def test_malformed_likelihood_axis_and_source_union_fail_closed(self):
        model, stack, case = *toy(), invented([4, 31])
        reference = original(model, stack, case)

        def wrong_score(prompt, target):
            answer = answer_likelihood(model, stack, prompt, target, nullcontext, device="cpu")
            return NativeLikelihood(answer.words.to(torch.bfloat16))

        with self.assertRaisesRegex(ValueError, "FP32 answer log probabilities"):
            driver(model, stack, case, reference, score=wrong_score)
        self.assert_detached(model, stack)
        case.row["views"]["removed"][8] += 1
        with self.assertRaisesRegex(ValueError, "outside the frozen source union"):
            driver(model, stack, case, reference)
        self.assert_detached(model, stack)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
