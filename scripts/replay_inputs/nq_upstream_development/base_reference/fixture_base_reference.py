#!/usr/bin/env python3
"""Invented-only checks for stock likelihood scheduling and paired intervals."""
import unittest

import numpy as np

from run_base_reference import CONTRASTS, DRAW_COUNT, DRAW_SEED, MEASURES, WORLDS, collect, paired_summary


class BaseReferenceFixture(unittest.TestCase):
    def make_rows(self):
        return [
            {"prompt_width": 3000 + 1000 * i, "views": {world: (i, world) for world in WORLDS},
             "target": [91, 92] if i % 2 else [91]}
            for i in range(4)
        ]

    def test_fixed_order_same_target_and_paired_indices(self):
        rows = self.make_rows()
        visits = []

        def score(prompt, target):
            i, world = prompt
            self.assertIs(target, rows[i]["target"])
            visits.append(prompt)
            cost = {"intact": 1.0, "removed": 3.0, "sham": 3.0 - i}[world]
            return {"mean": -cost, "first": -cost, "summed": -cost * len(target)}

        values, bands = collect(rows, score)
        expected_visits = [(i, WORLDS[(i + shift) % 3]) for i in range(len(rows)) for shift in range(3)]
        self.assertEqual(visits, expected_visits)
        self.assertEqual(bands, {"2k-4k": 2, "4k-8k": 2})
        self.assertEqual(values.shape, (4, 3, 3))
        paired, means = paired_summary(values)
        self.assertEqual(means["removed"]["mean"], -3.0)
        draws = np.random.Generator(np.random.PCG64(DRAW_SEED)).integers(
            0, len(rows), size=(DRAW_COUNT, len(rows)), dtype=np.int64
        )
        for name, world in zip(CONTRASTS, ("sham", "intact"), strict=True):
            difference = values[:, WORLDS.index(world)] - values[:, WORLDS.index("removed")]
            direct = np.quantile(difference[draws].mean(axis=1), [0.025, 0.975], axis=0, method="linear")
            for k, measure in enumerate(MEASURES):
                q = paired[name][measure]
                self.assertEqual(q["ci95"], direct[:, k].tolist())
                self.assertEqual(q["mean"], difference[:, k].mean())
        self.assertEqual(paired["sham_minus_removed"]["mean"]["ties"], 1)
        self.assertEqual(paired["sham_minus_removed"]["mean"]["positive_articles"], 3)

    def test_nonfinite_wrong_target_and_negative_difference(self):
        rows = self.make_rows()
        with self.assertRaisesRegex(ValueError, "finite"):
            collect(rows, lambda *_: {"mean": float("nan"), "first": -1.0, "summed": -1.0})
        with self.assertRaisesRegex(ValueError, "normalization"):
            collect(rows, lambda *_: {"mean": -1.0, "first": -1.0, "summed": -2.0})
        tied = np.zeros((2, 3, 3), dtype=np.float64)
        tied[:, 2] -= 1.0
        margins, _ = paired_summary(tied)
        self.assertEqual(margins["sham_minus_removed"]["first"]["ci95"], [-1.0, -1.0])
        self.assertEqual(margins["sham_minus_removed"]["first"]["negative_articles"], 2)
        self.assertEqual(margins["intact_minus_removed"]["first"]["ties"], 2)


if __name__ == "__main__":
    unittest.main()
