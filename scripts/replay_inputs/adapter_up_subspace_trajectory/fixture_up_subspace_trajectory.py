"""Generated-only tests for rank, projector geometry, and archive admission."""

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import math
import unittest

import torch

import up_subspace_trajectory as m


DTYPE = torch.float64


def dense_projector(weight):
    return weight @ torch.linalg.solve(weight.T @ weight, weight.T)


def representation_geometry(deltas):
    """Invented primary summaries apart from the physical comparison code."""
    return {name: {"within_fit_age_pairs": [
        {"ages": list(m.PRIMARY_AGES), "arm": arm, "seed": seed,
         "affinity": .3 + (float(deltas[idx]) if arm == "top4-silu" else 0.)}
        for idx, seed in enumerate(m.SEEDS) for arm in m.ARMS]}
        for name in m.PRECISIONS}


class GeometryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.a = torch.eye(4, dtype=DTYPE)[:, :2]
        self.b = torch.tensor([[.6, 0.], [0., .8], [.8, 0.], [0., .6]], dtype=DTYPE)

    def compare(self, a, b):
        return m.basis_pair(m.make_basis(a), m.make_basis(b))

    def test_known_angles_dense_projector_and_geometric_invariances(self):
        got = self.compare(self.a, self.b)
        dense = float(torch.trace(dense_projector(self.a) @ dense_projector(self.b))) / 2.
        self.assertAlmostEqual(got["affinity"], .5, 13)
        self.assertAlmostEqual(got["affinity"], dense, 13)
        self.assertAlmostEqual(got["normalized_projector_distance"], math.sqrt(.5), 13)
        self.assertAlmostEqual(got["cosines"]["min"], .6, 13)
        self.assertAlmostEqual(got["cosines"]["p25"], .65, 13)
        self.assertAlmostEqual(got["cosines"]["median"], .7, 13)
        self.assertAlmostEqual(got["cosines"]["max"], .8, 13)
        self.assertAlmostEqual(got["cosines"]["mean"], .7, 13)
        for key, value in got.items():
            if "error" in key:
                self.assertLess(value, 1e-14)
        transform = torch.tensor([[2., -1.], [.3, 1.2]], dtype=DTYPE)
        orthogonal = torch.linalg.qr(torch.tensor([[1., 2., 0., 0.], [3., -1., 1., 0.],
                                                   [3., .5, -2., .7], [3., .5, 1., 2.]], dtype=DTYPE)).Q
        moved = self.compare(orthogonal @ self.a @ transform, orthogonal @ self.b)
        self.assertAlmostEqual(moved["affinity"], got["affinity"], 13)
        self.assertAlmostEqual(self.compare(self.b, self.a)["affinity"], got["affinity"], 13)
        self.assertAlmostEqual(self.compare(self.a, self.a @ transform)["affinity"], 1., 13)
        self.assertEqual(self.compare(self.a, torch.eye(4, dtype=DTYPE)[:, 2:])["affinity"], 0.)

    def test_precision_and_rank_are_checked_separately(self):
        same = self.compare(self.a, self.a.bfloat16().double())
        self.assertAlmostEqual(same["affinity"], 1., 13)
        bad = torch.tensor([[1., 1.], [1., 1.0001], [0., 0.], [0., 0.]], dtype=torch.float32)
        self.assertEqual(m.make_basis(bad.double()).audit["rank"], 2)
        with self.assertRaisesRegex(m.authority.ShapeStop, "rank-deficient"):
            m.make_basis(bad.bfloat16().double())
        near = self.a @ torch.diag(torch.tensor([1., 1e-18], dtype=DTYPE))
        with self.assertRaisesRegex(m.authority.ShapeStop, "rank-deficient"):
            m.make_basis(near)
        malformed = self.a.clone()
        malformed[0, 0] = torch.nan
        with self.assertRaisesRegex(m.authority.ShapeStop, "finite CPU FP64"):
            m.make_basis(malformed)
        wrong = m.Basis(self.a * 1.02, {})
        with self.assertRaisesRegex(m.authority.ShapeStop, "spectrum is out of range"):
            m.basis_pair(wrong, m.make_basis(self.a))
        too_short = m.make_basis(self.a[:, :1])
        with self.assertRaisesRegex(m.authority.ShapeStop, "equal-rank"):
            m.basis_pair(m.make_basis(self.a), too_short)

    def test_full_comparison_counts_and_no_basis_serialization(self):
        known_states = dict.fromkeys(m.STATES, self.a.float())
        sites = [m.measure_site(block, known_states) for block in m.BLOCKS]
        for site in sites:
            self.assertEqual(len(site["same_checkpoint_precision_pairs"]), 24)
            for representation in site["representations"].values():
                got = [len(representation[key]) for key in ("bases", "within_fit_age_pairs",
                       "same_age_matched_arm_pairs", "same_age_same_arm_cross_fit_pairs", "two_other_fit_affinity_means")]
                self.assertEqual(got, [24, 36, 12, 24, 24])
                for mean in representation["two_other_fit_affinity_means"]:
                    self.assertNotIn(mean["recipient_seed"], mean["donor_seeds"])
                    self.assertEqual(len(mean["donor_seeds"]), 2)
                    self.assertAlmostEqual(mean["mean_affinity"], 1., 13)
        self.assertNotIn('"frame"', json.dumps(sites, allow_nan=False))
        self.assertEqual(m.primary_summary(sites)["stored_fp32"]["primary_decision"],
                         "no_consistent_material_difference")
        missing = known_states.copy()
        missing.pop(m.STATES[0])
        with self.assertRaisesRegex(m.authority.ShapeStop, "missing or extra"):
            m.measure_site(8, missing)

    def test_no_material_direction_without_all_fixed_seeds(self):
        for differences, decision in (
            ((.08, .12, .054), "material_higher_silu_affinity"),
            ((-.08, -.12, -.054), "material_lower_silu_affinity"),
            ((.40, .30, -.01), "no_consistent_material_difference"),
            ((.40, .30, 0.), "no_consistent_material_difference"),
            ((.04, .03, .02), "no_consistent_material_difference"),
        ):
            with self.subTest(differences=differences):
                representations = representation_geometry(differences)
                sites = [{"block": block, "representations": representations if block == 16 else {}}
                         for block in m.BLOCKS]
                result = m.primary_summary(sites)
                self.assertEqual(result["stored_fp32"]["primary_decision"], decision)
                self.assertIsNone(result["rounded_bf16"]["primary_decision"])
        representations["stored_fp32"]["within_fit_age_pairs"].append(
            representations["stored_fp32"]["within_fit_age_pairs"][0])
        with self.assertRaisesRegex(m.authority.ShapeStop, "duplicated"):
            m.primary_summary(sites)

    def test_exact_checkpoint_loader_and_tamper_stop(self):
        training_identity = {"adamw": .1, "layers": tuple(m.LAYERS)}
        geometry = {"up": tuple(self.a.shape)}
        loader = m.authority.load_state
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            receipts = [(seed, {arm: (training_identity, {"checkpoints": {}, "training_receipt_sha256": "fixture"})
                                for arm in m.ARMS}) for seed in m.SEEDS]
            for (seed, arms), arm, age in product(receipts, m.ARMS, m.AGES):
                archive = work / f"adapter-{seed}-{arm}-{age}.pt"
                tensors = {f"{slot}.up.weight": self.a.float()*(slot+1) for slot in range(len(m.LAYERS))}
                torch.save({"step": age, "adapter": tensors, "identity": training_identity}, archive)
                arms[arm][1]["checkpoints"][str(age)] = m.authority.digest(archive.read_bytes())

            def fixture_loader(path, pin, age, identity):
                return loader(path, pin, age, identity, shapes=geometry, layers=m.LAYERS)

            with patch.object(m.authority, "registered_fits", return_value=receipts), \
                 patch.object(m.authority, "load_state", side_effect=fixture_loader) as authenticated:
                block_weights, provenance = m.load_grid(work, work / "unused-fixture-authority.json")
                self.assertEqual(authenticated.call_count, 24)
                self.assertEqual(len(provenance), 3)
                self.assertEqual(tuple(block_weights), m.BLOCKS)
                self.assertTrue(all(set(rows) == set(m.STATES) for rows in block_weights.values()))
                changed = next(work.glob("adapter-*.pt"))
                changed.write_bytes(changed.read_bytes() + b"\x00")
                with self.assertRaisesRegex(m.authority.ShapeStop, "registered bytes"):
                    m.load_grid(work, work / "unused-fixture-authority.json")
                with self.assertRaisesRegex(m.authority.ShapeStop, "independent protocol pin"):
                    m.run(work, work/"unused", work/"unused", "0"*64)


if __name__ == "__main__":
    unittest.main()
