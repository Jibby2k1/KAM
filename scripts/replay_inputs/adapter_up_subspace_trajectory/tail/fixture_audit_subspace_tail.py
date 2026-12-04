"""Generated tests of the geometric identities and fail-closed projection tooling."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import math
import unittest

import torch

import audit_subspace_tail as m


class GeometryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.a = torch.eye(4, dtype=torch.float64)[:, :2]
        self.b = torch.tensor([[.6, 0.], [0., .8], [.8, 0.], [0., .6]], dtype=torch.float64)

    def test_exact_worst_gap_and_weights(self):
        a_weight = self.a @ torch.diag(torch.tensor([1., 10.], dtype=torch.float64))
        b_weight = self.b @ torch.diag(torch.tensor([10., 1.], dtype=torch.float64))
        a = SimpleNamespace(frame=self.a, audit={"sigma_max": 10.})
        b = SimpleNamespace(frame=self.b, audit={"sigma_max": 10.})
        old = {"affinity": .5, "cosines": {"min": .6}}
        derived = m.pair_summary(.5, .6, rank=2)
        projector_difference = self.a @ self.a.T - self.b @ self.b.T
        self.assertAlmostEqual(derived["operator_gap"], float(torch.linalg.matrix_norm(projector_difference, ord=2)))
        self.assertAlmostEqual(derived["operator_gap"], .8)
        self.assertAlmostEqual(derived["affinity_only_operator_upper_bound"], 1.)
        self.assertAlmostEqual(derived["max_principal_angle_degrees"], math.degrees(math.acos(.6)))
        got = m.spectrum_report(a, b, a_weight, b_weight, old, derived)
        self.assertAlmostEqual(got["left_to_right_relative_up_operator_leakage"], .6)
        self.assertAlmostEqual(got["right_to_left_relative_up_operator_leakage"], .8)
        self.assertEqual(got["directions_with_loss_at_least"], {"0.1": 2, "0.25": 2, "0.5": 2, "0.75": 1, "0.9": 0})
        self.assertAlmostEqual(got["tail_loss_share"]["1"], .64)
        with self.assertRaisesRegex(ValueError, "failed replay"):
            m.spectrum_report(a, b, a_weight, b_weight, {**old, "affinity": .49}, derived)

    def test_affinity_alone_sharp_and_two_geometry_controls(self):
        rank = 64
        all_equal = m.pair_summary(.98608, math.sqrt(.98608), rank=rank)
        concentrate = m.pair_summary(.98608, math.sqrt(1-rank*(1-.98608)), rank=rank)
        self.assertEqual(all_equal["mean_affinity"], concentrate["mean_affinity"])
        self.assertAlmostEqual(concentrate["operator_gap"], concentrate["affinity_only_operator_upper_bound"])
        self.assertAlmostEqual(concentrate["operator_gap"]/all_equal["operator_gap"], 8.)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            m.pair_summary(1., 0.)
        with self.assertRaisesRegex(ValueError, "closed unit interval"):
            m.pair_summary(float("nan"), 1.)
        exact = SimpleNamespace(frame=self.a, audit={"sigma_max": 1.})
        unchanged = m.spectrum_report(exact, exact, self.a, self.a,
                                      {"affinity": 1., "cosines": {"min": 1.}}, m.pair_summary(1., 1.))
        self.assertIsNone(unchanged["tail_loss_share"])
        self.assertEqual(unchanged["left_to_right_relative_up_operator_leakage"], 0.)

    def test_byte_authority(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "safe.json"
            path.write_bytes(b"{}")
            pin = sha256(b"{}").hexdigest()
            self.assertEqual(m.exact_bytes(path, pin), b"{}")
            path.write_bytes(b"{}\n")
            with self.assertRaisesRegex(ValueError, "Unexpected bytes"):
                m.exact_bytes(path, pin)

    def test_registered_pairs_and_tail_sink(self):
        original = m.load_worker()
        states = dict.fromkeys(m.STATES, self.a.float())
        invented = {"sites": [original.measure_site(block, states) for block in m.BLOCKS]}

        def replay(block, left, right, parent, derived):
            self.assertIn(block, m.BLOCKS)
            self.assertIn(left[1], states)
            self.assertIn(right[1], states)
            basis = original.make_basis(self.a)
            return m.spectrum_report(basis, basis, self.a, self.a, parent, derived)

        result = m.receipt_projection(invented, replay)
        self.assertEqual(result["comparison_count"], 672)
        self.assertEqual(len(result["paired_age_contrasts"]), 48)
        self.assertTrue(all(row["new_spectrum"]["tail_loss_share"] is None for row in result["pairs"]))
        invented["sites"][0]["same_checkpoint_precision_pairs"][0]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "pair order"):
            m.receipt_projection(invented)


if __name__ == "__main__":
    unittest.main()
