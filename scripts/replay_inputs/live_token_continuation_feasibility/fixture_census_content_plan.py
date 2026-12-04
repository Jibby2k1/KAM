"""Invented owner-array replay of the protected-reference and maximal-suffix join."""
from hashlib import sha256
import json
import unittest

import numpy as np
import torch

import census_content_plan as pipeline
import content_checks as content
import continuation_core as trainer
import positional_pack as positions


def inventory():
    words = {name: np.arange(18_000, dtype="<u4") + 20_000 * (index + 1)
             for index, name in enumerate(positions.DOMAINS)}
    words["code"][1400:1528] = words["wiki"][2300:2428]
    tapes = {key: content.TokenTape(array, ((0, len(array)),)) for key, array in words.items()}
    protected = content.TokenTape(words["wiki"][1000:1016].copy(), ((0, 16),))
    historic = content.TokenTape(words["wiki"][:513].copy(), ((0, 513),))
    reservations = {"historical": (content.ReferenceInterval(historic, 0, 513, 128),),
                    "held": (content.ReferenceInterval(protected, 0, 16, 16),)}
    consumed = {key: [(0, 513)] for key in tapes}
    return tapes, consumed, reservations


def contains(array, target):
    return any(np.array_equal(array[i:i + len(target)], target)
               for i in range(len(array) - len(target) + 1))


class ContentCensus(unittest.TestCase):
    def test_exact_word_reservations_and_shared_plan(self):
        tapes, consumed, reservations = inventory()
        result = pipeline.assemble(tapes, consumed, reservations, admission_spec_sha256="1" * 64, steps=3)
        repeat = pipeline.assemble(tapes, consumed, reservations, admission_spec_sha256="1" * 64, steps=3)
        self.assertEqual(result, repeat)
        self.assertTrue(result.audit["admitted"])
        self.assertEqual(result.audit["recurrent_classes"], 1)
        self.assertEqual(result.audit["exact_reference_hits"]["held"], {"wiki": 1, "code": 0, "math": 0})
        self.assertEqual(result.audit["selected_distinct_windows"], 24)
        protected = tapes["wiki"].words[1000:1016]
        repeated = tapes["wiki"].words[2300:2428]
        packed_digests = []
        for ordinal in range(3):
            packed = pipeline.packed_words(tapes, result.plan, ordinal)
            self.assertEqual(packed.shape, (8, 513))
            packed_digests.append(sha256(packed.tobytes()).hexdigest())
            for row in packed:
                self.assertFalse(contains(row, protected))
                self.assertFalse(contains(row, repeated))
        self.assertEqual(tuple(packed_digests), result.per_step_uint32_sha256)
        joined = b"".join(pipeline.packed_words(tapes, result.plan, ordinal).tobytes() for ordinal in range(3))
        self.assertEqual(sha256(joined).hexdigest(), result.packed_uint32_sha256)
        self.assertNotIn("per_step_uint32", json.dumps(result.audit))
        self.assertNotIn("shares_positional_starts", json.dumps(result.audit))
        self.assertIn("after_reference:held", result.audit["position_capacity_by_stage"])

    def test_shortage_does_not_select_an_order(self):
        result = pipeline.assemble(*inventory(), admission_spec_sha256="2" * 64)
        self.assertFalse(result.audit["admitted"])
        self.assertFalse(result.audit["windows_selected"])
        self.assertIsNone(result.plan)
        self.assertIsNone(result.per_step_uint32_sha256)
        self.assertIsNone(result.packed_uint32_sha256)
        self.assertNotIn("shared_order_sha256", result.audit)
        with self.assertRaises(ValueError):
            tapes, consumed, _ = inventory()
            pipeline.assemble(tapes, consumed, {}, admission_spec_sha256="2" * 64, steps=1)

    def test_substring_scope_with_exact_513_endpoints(self):
        length, width, span = 1600, 513, 128
        mask = positions.legal_start_mask(length, width, consumed_spans=[(513, 1087)])
        allowed = pipeline.occurrence_mask(mask, span)
        observed = np.flatnonzero(allowed).tolist()
        self.assertEqual(observed, list(range(386)) + list(range(1087, 1473)))
        self.assertFalse(pipeline.occurrence_mask(mask, 514).any())

    def test_full_generated_owner_manifest_binds_native_exposure(self):
        rng = np.random.default_rng(541)
        tapes = {}
        for name, windows in zip(positions.DOMAINS, (1026, 514, 514), strict=True):
            raw = rng.integers(0, 120_000, windows * positions.WINDOW, dtype=np.uint32)
            tapes[name] = content.TokenTape(raw, ((0, len(raw)),))
        reference = content.ReferenceInterval(tapes["wiki"], 0, 513, 128)
        result = pipeline.assemble(tapes, {name: [(0, 513)] for name in positions.DOMAINS},
                                   {"historical": (reference,)}, admission_spec_sha256="3" * 64)
        self.assertTrue(result.audit["admitted"])
        self.assertEqual(result.audit["selected_distinct_windows"], 2048)
        receipt = trainer.exposure_bytes(result.plan.schedule_sha256, result.packed_uint32_sha256,
                                         result.per_step_uint32_sha256)
        manifest_pin = sha256(receipt).hexdigest()
        binding = trainer.Binding(731201, "top4-linear", "a" * 64, "b" * 64, "c" * 64, manifest_pin)
        checked = trainer.Exposure.read(receipt, binding)
        recovered = sha256()
        for global_step in range(257, 513):
            words = pipeline.packed_words(tapes, result.plan, global_step - 257)
            self.assertEqual(trainer.packed_digest(torch.from_numpy(words.astype(np.int64))),
                             checked.expected_batch(global_step))
            recovered.update(words.tobytes())
        self.assertEqual(recovered.hexdigest(), checked.suffix_packed_words_sha256)


if __name__ == "__main__":
    unittest.main()
