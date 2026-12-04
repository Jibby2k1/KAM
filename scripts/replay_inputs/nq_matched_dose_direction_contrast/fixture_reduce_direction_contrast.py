"""Known paired contrasts and private-input redaction on generated case tapes."""

from copy import deepcopy
import json
import unittest

import numpy as np

from fixture_reduce_behavior import fixture
from reduce_behavior import SEEDS, SILU, STATES, analyze as original_analyze
from reduce_direction_contrast import PREDECESSOR_AGGREGATE_SHA256, analyze


def run(generated):
    return analyze(*generated, predecessor_aggregate_sha256=PREDECESSOR_AGGREGATE_SHA256)


class DirectionContrast(unittest.TestCase):
    def test_analytic_cells_and_interactions(self):
        generated = fixture()
        receipt = run(generated)
        p = receipt["primary"]["specificity"]
        movement = np.arange(16) / 1024.
        self.assertEqual(p["mean"], -.15625 - movement.mean())
        self.assertEqual(list(p["by_fit"].values()), [p["mean"] - (f - 1) / 256. for f in range(3)])
        self.assertEqual(list(p["by_width"].values()), [-.15625 - block.mean() for block in np.split(movement, 2)])
        self.assertEqual(receipt["primary"]["editorial_transport"]["mean"], 0.)
        self.assertEqual(receipt["primary"]["witness_transport"]["mean"], p["mean"])
        other = receipt["other_cells"]
        self.assertEqual(len(other), 7)
        self.assertEqual(other["top4-linear:256:high"]["specificity"]["mean"], -.0625)
        self.assertEqual(other["top4-linear:64:high"]["specificity"]["mean"], .0625)
        self.assertEqual(other["top4-silu:64:high"]["specificity"]["mean"], .03125)
        self.assertEqual(other["top4-silu:256:low"]["specificity"]["mean"], p["mean"] / 2.)
        crossed = receipt["direction_by_architecture"]
        self.assertEqual(crossed["256:high"]["specificity"]["mean"], -.09375 - movement.mean())
        self.assertEqual(crossed["64:high"]["specificity"]["mean"], -.03125)
        learning = receipt["change_in_direction_by_architecture_256_minus_64"]
        self.assertEqual(learning["high"]["specificity"]["mean"], -.0625 - movement.mean())
        previous = original_analyze(*generated)["by_state_direction_and_dose"]["top4-silu:256"]
        self.assertEqual(p["mean"], previous["x"]["high"]["specificity"]["mean"] -
                         previous["u"]["high"]["specificity"]["mean"])

    def test_pairing_and_determinism(self):
        tape = fixture()
        receipt = run(tape)
        generator = np.random.Generator(np.random.PCG64(270411))
        indices = [generator.integers(0, 8, size=(20000, 8)) for _ in range(2)]
        rows = -.15625 - np.arange(16) / 1024.
        draws = (rows[:8][indices[0]].mean(axis=1) + rows[8:][indices[1]].mean(axis=1)) / 2.
        pointwise = np.quantile(draws, (.025, .975)).tolist()
        self.assertEqual(receipt["primary"]["specificity"]["paired_pointwise_ci95"], pointwise)
        self.assertEqual(receipt["other_cells"]["top4-silu:256:low"]["specificity"]["paired_pointwise_ci95"],
                         [p / 2. for p in pointwise])
        self.assertEqual(receipt, run(tape))

    def test_common_within_article_shock_cancels_before_bootstrap(self):
        records, roster = fixture()
        changed = deepcopy(records)
        for seed in SEEDS:
            for i in range(16):
                row = changed[seed][(SILU, 256)][i]
                for component in ("x", "u"):
                    item = row["matched"]["W"]["removed"][component]["high"]["score"]
                    item["mean"] += (i / 64.)
        self.assertEqual(run((records, roster))["primary"], run((changed, roster))["primary"])

    def test_old_pin_and_parent_controls_fail_closed(self):
        tape = fixture()
        with self.assertRaisesRegex(ValueError, "predecessor aggregate differs"):
            analyze(*tape, predecessor_aggregate_sha256="0" * 64)
        raw, roster = tape
        raw[SEEDS[0]][STATES[0]][0]["controls"]["dose_preflight_replayed_exact"] = False
        with self.assertRaisesRegex(ValueError, "failed exact control"):
            run((raw, roster))

    def test_only_safe_scalar_summaries(self):
        records, roster = fixture()
        released = run((records, roster))
        self.assertNotIn("decision", released)
        payload = json.dumps(released, allow_nan=False)
        for row in roster:
            self.assertNotIn(row["id"], payload)
        for field in ("rows", "logits", "activations", "numerator", "native_width"):
            self.assertNotIn(f'"{field}"', payload)


if __name__ == "__main__":
    unittest.main()
