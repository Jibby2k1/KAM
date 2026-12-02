"""Offline E373 checks using only generated CPU tensors and pinned aggregate commitments."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import unittest

import torch

from fixture_e355 import Fixture as Inherited
from fixture_e355 import toy_weight
from projection_e355 import BATCHES, CANDIDATE_IDS, FAMILIES, LANES, make_states, pack, same_bits
from reduction_e373 import MODES, classify, fresh_states, grade_cell, observe_case, reduction_sweep, totals
from run_e355 import canonical
from run_e373 import HISTORY, PROTOCOL, STUDY, lock_history


class FakeMatmul:
    def __init__(self, initial=True):
        self.initial = initial
        self.writes = []

    @property
    def allow_bf16_reduced_precision_reduction(self):
        return self.initial

    @allow_bf16_reduced_precision_reduction.setter
    def allow_bf16_reduced_precision_reduction(self, value):
        self.writes.append(value)
        self.initial = value


class Fixture(unittest.TestCase):
    def test_exact_bool_switch_and_failure_restoration(self):
        calls = []
        fake = FakeMatmul()

        def observe(name):
            calls.append((name, fake.initial))
            return name

        ret = reduction_sweep(fake, lambda: None, observe)
        self.assertEqual(tuple(ret), MODES)
        self.assertEqual(calls, list(zip(MODES, (True, False, True), strict=True)))
        self.assertEqual(fake.writes, [False, True])
        self.assertIs(fake.initial, True)
        with self.assertRaisesRegex(ValueError, "setting_not_stock"):
            reduction_sweep(FakeMatmul(initial=False), lambda: None, observe)

        failure = FakeMatmul()

        def blow_up(mode):
            if mode == "off":
                raise RuntimeError("generated injected failure")

        with self.assertRaisesRegex(RuntimeError, "generated injected"):
            reduction_sweep(failure, lambda: None, blow_up)
        self.assertEqual(failure.writes, [False, True])
        self.assertIs(failure.initial, True)

    def test_new_control_panel_has_same_complete_shape_and_independent_signal(self):
        w = toy_weight()[list(CANDIDATE_IDS[:2])].contiguous()
        for batch in BATCHES:
            original = make_states(torch, batch, w.shape[1], w)
            fresh = fresh_states(torch, batch, w.shape[1], w)
            replay = fresh_states(torch, batch, w.shape[1], w)
            self.assertEqual(tuple(fresh), FAMILIES)
            for key in FAMILIES:
                self.assertTrue(same_bits(torch, replay[key], fresh[key]))
                self.assertEqual(tuple(fresh[key].shape), (batch, 1, w.shape[1]))
                self.assertEqual(same_bits(torch, original[key], fresh[key]),
                                 key[0] in {"zero", "signed_zero"})

    def test_physical_shape_operations_share_a_float_storage_scope(self):
        w = toy_weight()
        x = make_states(torch, 2, w.shape[1], w[list(CANDIDATE_IDS[:2])].contiguous())["random", 1.0]
        for k in (2, 3, 4):
            packs, packing = pack(torch, w, CANDIDATE_IDS[:k])
            logits, diag, stable = observe_case(torch, x, w, packs)
            self.assertTrue(stable and packing["prepacked_selected_weight_bit_identity"])
            self.assertEqual(tuple(logits), LANES)
            self.assertTrue(all(t.shape == (2, k) and t.dtype == torch.bfloat16 and t.device.type == "cpu"
                                for t in logits.values()))
            self.assertTrue(all(diag[lane]["compared_values"] == 2 * k for lane in LANES[1:]))

    def test_exact_reference_and_internal_off_parity_are_distinct(self):
        def value(rows):
            return torch.tensor(rows, dtype=torch.bfloat16)

        stock = value([[-0.0, 1.0, 1.0], [0.0, 2.0, 1.0]])
        drifted = value([[0.0, 1.0, 1.5], [0.0, 2.5, 1.0]])
        initial_on = {lane: stock for lane in LANES}
        internal_off = {lane: drifted for lane in LANES}
        contrasts = grade_cell(torch, {MODES[0]: initial_on, MODES[1]: internal_off, MODES[2]: initial_on})
        initial = totals([contrasts])
        verdict = classify(initial, True, True)
        self.assertEqual(verdict["within_off_full_vs_alternative_exact"], {key: True for key in LANES[1:]})
        self.assertFalse(verdict["untouched_full_on_vs_full_off_exact"])
        self.assertEqual(verdict["alternative_off_vs_untouched_full_on_exact"], {key: False for key in LANES[1:]})
        comp = initial[f"vs_untouched_full_on/off/{LANES[1]}"]
        self.assertEqual(comp["raw_BF16_bit_mismatch_count"], 3)
        self.assertEqual(comp["numeric_mismatch_count"], 2)
        self.assertEqual(comp["signed_zero_only_mismatch_count"], 1)
        self.assertEqual(comp["original/canonical_winner_changes"], 1)
        self.assertEqual(comp["reversed/canonical_winner_changes"], 0)
        self.assertEqual(comp["original/top_tie_presence_changes"], 1)
        self.assertEqual(comp["reversed/top_argmax_set_changes"], 1)

    def test_history_or_replay_miss_never_qualifies_any_lane(self):
        a = torch.tensor([[3.0, 2.0]], dtype=torch.bfloat16)
        b = torch.tensor([[2.0, 3.0]], dtype=torch.bfloat16)
        stock = {lane: a for lane in LANES}
        corrupted = {**stock, LANES[-1]: b}
        yes = totals([grade_cell(torch, {mode: stock for mode in MODES})])
        no = totals([grade_cell(torch, {**{mode: stock for mode in MODES}, "on_restored": corrupted})])
        checks = "alternative_off_generated_all_bit_candidates_for_separate_native_study"
        self.assertTrue(all(classify(yes, True, True)[checks].values()))
        for data, stable, historical in ((no, True, True), (yes, False, True), (yes, True, False)):
            self.assertFalse(any(classify(data, stable, historical)[checks].values()))
        self.assertFalse(classify(yes, True, True)["serving_replacement_or_latency_promoted"])

    def test_historical_count_ledger_shape_and_exact_native_domain(self):
        import json

        body = Path(__file__).with_name("HISTORY_E355.safe.json").read_bytes()
        self.assertEqual(sha256(body).hexdigest(), HISTORY)
        histories = json.loads(body)
        for tag in ("l4", "rtx"):
            item = histories["devices"][tag]
            check = lock_history(tag, item["runtime"])
            self.assertEqual(check, item)
            self.assertEqual(sum(len(digests) for digests in check["numerical_case_signature_sha256"].values()), 156)
            self.assertTrue(all(v > 0 for v in check["total_parent_BF16_mismatches"].values()))
            wrong = {**item["runtime"], "torch": "2.9"}
            with self.assertRaisesRegex(ValueError, "predecessor_ledger"):
                lock_history(tag, wrong)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--receipt", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    batches = unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(Inherited),
                                  unittest.defaultTestLoader.loadTestsFromTestCase(Fixture)])
    result = unittest.TextTestRunner().run(batches)
    if not result.wasSuccessful() or result.testsRun != 13:
        return 2
    if args.receipt:
        receipt = {"study": STUDY, "protocol_sha256": PROTOCOL, "generated_only": True,
                   "native_weights_and_benchmark_inputs_opened": False,
                   "original_E355_CPU_regression_passed": True, "checks": 6}
        with args.receipt.open("xb") as stream:
            stream.write(canonical(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
