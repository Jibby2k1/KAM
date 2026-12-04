"""Generated-only tests for role pairing and the NQ matched-dose estimands."""

from copy import deepcopy
from hashlib import sha256
import json
import unittest

import numpy as np

from reduce_behavior import (
    BANKS, BANDS, BOOTSTRAP_SEED, DIRECTIONS, DOSES, DRAWS, HOSTS, LINEAR, SEEDS, SILU, STATES, analyze,
)


def fixture():
    roster = [{"id": sha256(f"generated article {i}".encode()).hexdigest(),
               "width": 3000 + i if i < 8 else 5000 + i} for i in range(16)]
    for i, row in enumerate(roster):
        row["native_width"] = row["width"] + (3 if i in (0, 14) else 0)
    values = {}
    controls = {}
    for f, seed in enumerate(SEEDS):
        values[seed] = {}
        for s, state in enumerate(STATES):
            cases = []
            for i, case in enumerate(roster):
                scalar = (0., .125, .03125, .21875)[s]
                if state == (SILU, 256):
                    scalar += i / 1024. + (f - 1) / 256.
                stock = {host: score(-3.0 - (i + f + h) / 16.) for h, host in enumerate(HOSTS)}
                matched = {}
                for g, bank in enumerate(BANKS):
                    matched[bank] = {}
                    for h, host in enumerate(HOSTS):
                        matched[bank][host] = {}
                        for j, direction in enumerate(DIRECTIONS):
                            matched[bank][host][direction] = {}
                            endpoint = 2. + (s + g + h + j) / 8.
                            for d, dose in enumerate(DOSES):
                                transfer = (.125 + scalar if j == 1 else .1875) if g == 0 else .03125
                                transfer *= .5 if d == 0 else 1.
                                common_recipient_shift = (i + s + g) / 128.
                                edited = stock[host]["mean"] + common_recipient_shift + (transfer if h == 0 else -transfer)
                                target = .375 * 2. * (2 ** d)
                                physical = {"target_rms": target, "rms_row_l2": target, "relative_error": 0.,
                                            "cosine_to_full_ray": 1., "full_rms_row_l2": endpoint,
                                            "numerator": 16384 * (d + 1), "denominator": 262144,
                                            "changed_rows": 2, "rows": 2, "unchanged_rows_exact": True,
                                            "host_pipeline_exact": True}
                                matched[bank][host][direction][dose] = {"score": score(edited), "physical": physical}
                unhooked = 2 if i in (1, 14) else 0
                controls = {"native_forwards": 20 + unhooked, "passive_stock_forwards": 2,
                            "edited_source_forwards": 16, "unhooked_stock_exact_checks": unhooked,
                            "post_block_union_self_word_checks": 2, "cpu_native_crossed_words_exact": True,
                            "dose_preflight_replayed_exact": True}
                cases.append({"id": case["id"], "stock": stock, "matched": matched, "controls": controls})
            values[seed][state] = cases
    return values, roster


def score(value):
    return {"mean": value, "first": value, "summed": 2 * value}


def leaf(tapes):
    return tapes[SEEDS[0]][STATES[0]][0]["matched"]["W"]["removed"]["x"]["low"]


class DevelopmentBehavior(unittest.TestCase):
    def test_registered_contrasts_and_pairing(self):
        receipt = analyze(*fixture())
        primary = receipt["primary"]["late_u_silu_minus_linear"]
        estimate = primary["specificity"]
        self.assertEqual(estimate["mean"], .09375 + 7.5 / 1024.)
        self.assertEqual(estimate["by_width"], dict(zip(BANDS, [.09375 + 3.5 / 1024, .09375 + 11.5 / 1024])))
        self.assertEqual(list(estimate["by_fit"].values()),
                         [.09375 + 7.5 / 1024. + (f - 1) / 256. for f in range(3)])
        self.assertEqual(primary["editorial_transport"]["mean"], 0.)
        self.assertEqual(primary["witness_transport"]["mean"], estimate["mean"])
        secondary = receipt["secondary_high_dose"]
        self.assertEqual(secondary["u_learning_interaction"]["specificity"]["mean"], .0625 + 7.5 / 1024.)
        self.assertEqual(secondary["late_x_silu_minus_linear_control"]["specificity"]["mean"], 0.)
        self.assertEqual(receipt["descriptive_low_dose"]["late_u_silu_minus_linear"]["specificity"]["mean"],
                         estimate["mean"] / 2.)
        self.assertNotIn("decision", receipt)

    def test_pairwise_percentile_parity_and_safe_release(self):
        tapes, roster = fixture()
        receipt = analyze(tapes, roster)
        rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
        rows = .09375 + np.arange(16) / 1024.
        choices = [rng.integers(PER, size=(DRAWS, PER)) for PER in (8, 8)]
        draw = (rows[:8][choices[0]].mean(axis=1) + rows[8:][choices[1]].mean(axis=1)) / 2
        self.assertEqual(receipt["primary"]["late_u_silu_minus_linear"]["specificity"]["paired_pointwise_ci95"],
                         np.quantile(draw, [.025, .975]).tolist())
        safe = json.dumps(receipt)
        self.assertNotIn(roster[0]["id"], safe)
        self.assertNotIn("numerator", safe)
        self.assertEqual(receipt, analyze(tapes, roster))

    def test_exact_order_and_dark_roles(self):
        tapes, roster = fixture()
        missing = deepcopy(tapes)
        del missing[SEEDS[0]][STATES[0]]
        with self.assertRaisesRegex(ValueError, "wrong fixed checkpoint"):
            analyze(missing, roster)
        swapped = deepcopy(tapes)
        swapped[SEEDS[0]][STATES[0]][:2] = reversed(swapped[SEEDS[0]][STATES[0]][:2])
        with self.assertRaisesRegex(ValueError, "immutable engineering roster"):
            analyze(swapped, roster)
        bad_roster = deepcopy(roster)
        bad_roster[0]["width"] = 5000
        with self.assertRaisesRegex(ValueError, "width or role order"):
            analyze(tapes, bad_roster)

    def test_physical_gate_and_cross_state_common_target(self):
        tapes, roster = fixture()
        invalid = deepcopy(tapes)
        leaf(invalid)["physical"]["cosine_to_full_ray"] = .94
        with self.assertRaisesRegex(ValueError, "physical bounds"):
            analyze(invalid, roster)
        invalid = deepcopy(tapes)
        leaf(invalid)["physical"]["host_pipeline_exact"] = False
        with self.assertRaisesRegex(ValueError, "represented-write fidelity"):
            analyze(invalid, roster)
        invalid = deepcopy(tapes)
        case = invalid[SEEDS[0]][STATES[0]][0]
        for bank in BANKS:
            for host in HOSTS:
                for direction in DIRECTIONS:
                    for dose in DOSES:
                        physical = case["matched"][bank][host][direction][dose]["physical"]
                        physical["target_rms"] *= .99
                        physical["rms_row_l2"] *= .99
        with self.assertRaisesRegex(ValueError, "exact common article-fit dose"):
            analyze(invalid, roster)

    def test_exact_native_replays_and_fixed_extrema(self):
        tapes, roster = fixture()
        invalid = deepcopy(tapes)
        invalid[SEEDS[0]][STATES[0]][0]["controls"]["dose_preflight_replayed_exact"] = False
        with self.assertRaisesRegex(ValueError, "failed exact control"):
            analyze(invalid, roster)
        invalid = deepcopy(tapes)
        a, b = invalid[SEEDS[0]][STATES[0]][:2]
        a["controls"], b["controls"] = b["controls"], a["controls"]
        with self.assertRaisesRegex(ValueError, "missing fixed native-width extrema"):
            analyze(invalid, roster)

    def test_fail_nonfinite_bad_signed_world_and_missing_dose(self):
        tapes, roster = fixture()
        invalid = deepcopy(tapes)
        leaf(invalid)["score"]["mean"] = np.nan
        with self.assertRaisesRegex(ValueError, "invalid native log-likelihood"):
            analyze(invalid, roster)
        invalid = deepcopy(tapes)
        lose_bank = invalid[SEEDS[0]][STATES[0]][0]["matched"]["W"]
        del lose_bank["sham"]
        with self.assertRaisesRegex(ValueError, "missing paired"):
            analyze(invalid, roster)
        invalid = deepcopy(tapes)
        dose_bank = invalid[SEEDS[0]][STATES[0]][0]["matched"]["W"]["removed"]["x"]
        dose_bank["high"]["physical"]["numerator"] = dose_bank["low"]["physical"]["numerator"]
        with self.assertRaisesRegex(ValueError, "two doses do not share"):
            analyze(invalid, roster)


if __name__ == "__main__":
    unittest.main()
