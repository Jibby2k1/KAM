"""Generated fixtures for the WikiSQL singleton stock engineering reducer."""

from copy import deepcopy
import hashlib
import json
import unittest

import numpy as np

from reduce_singleton_stock import (
    GEOMETRY_RECEIPT_SHA256, OWNER_STUDY, PROTOCOL_SHA256, SHARDS, STRATA, score,
)


def opaque(s):
    return hashlib.sha256(str(s).encode()).hexdigest()


def fixture(*, passes=(12, 12), failing_margin=0., passing_strength=1., neutral_magnitude=.25):
    owner = {"study": OWNER_STUDY, "protocol_sha256": PROTOCOL_SHA256,
             "geometry_receipt_sha256": GEOMETRY_RECEIPT_SHA256,
             "option_token_ids": [32, 33], "cases": []}
    worker = {s: [] for s in SHARDS}
    for band, stratum in enumerate(STRATA):
        for family in range(12):
            case_id = opaque(("generated case", band, family))
            shard = family % len(SHARDS)
            owner_views = []
            for q in (0, 1):
                for option in (0, 1):
                    gold = (q + option + family + band) % 2
                    labels = {"original": 32 + gold, "swapped": 33 - gold}
                    for world in ("original", "swapped", "neutral"):
                        view_id = opaque(("generated view", case_id, q, option, world))
                        worlds = ["original", "swapped"] if world == "neutral" else [world]
                        sign = 1. if labels[worlds[0]] == 33 else -1.
                        strength = (neutral_magnitude if world == "neutral"
                                    else (passing_strength if family < passes[band] else failing_margin))
                        margin = sign * strength
                        argmax = 32 if margin <= 0 else 33
                        owner_views.append({"id": view_id, "kind": "shared_neutral" if world == "neutral" else "table",
                                            "question_index": q, "option_order": [option, 1 - option],
                                            "worlds": worlds,
                                            "gold_token_by_world": {w: labels[w] for w in worlds}})
                        worker[shard].append({"case_id": case_id, "id": view_id, "a_logit": 0.,
                                              "b_logit": float(np.float32(margin)), "top1_token_id": argmax})
            owner["cases"].append({"case_id": case_id, "component_commitment": opaque(("fixture", band, family)),
                                   "stratum": stratum, "shard_index": shard, "views": owner_views})
    for rows in worker.values():
        rows.sort(key=lambda row: row["id"])
    return owner, worker


def overwrite_record(worker, target, **updates):
    for record in (row for shard in worker.values() for row in shard):
        if record["id"] == target:
            record.update(updates)
            return
    raise AssertionError("fixture record not found")


class SingletonStock(unittest.TestCase):
    def test_perfect_table_shared_neutral_and_strict_gates(self):
        out = score(*fixture())
        self.assertEqual(out["decision"], "reader-competency-pass")
        self.assertEqual(out["families"], 24)
        self.assertEqual(out["physical_neutral_views_reused_between_worlds"], 96)
        self.assertEqual(out["signed_table_margin"]["pointwise_interval95"], [1.0, 1.0])
        pooled = out["pooled"]
        for world in ("original", "swapped", "joint"):
            self.assertEqual(pooled[world]["choice_accuracy"], 1.)
            self.assertEqual(pooled[world]["strict_family_exact"], 24)
            self.assertEqual(pooled[world]["all_mirror_pairs"], pooled[world]["same_choice_after_option_mirror"])
        self.assertEqual(pooled["shared_neutral_against_original"]["mean_signed_margin"], .25)
        self.assertEqual(pooled["shared_neutral_against_swapped"]["mean_signed_margin"], -.25)
        self.assertEqual(pooled["shared_neutral_margin_sum"], 0.)
        serial = json.dumps(out)
        owner, _ = fixture()
        self.assertNotIn(owner["cases"][0]["case_id"], serial)

    def test_threshold_at_exactly_twelve_joint_and_five_in_small_stratum(self):
        out = score(*fixture(passes=(5, 7)))
        self.assertEqual(out["pooled"]["joint"]["strict_family_exact"], 12)
        self.assertEqual(out["stratified"]["same_question_shell"]["joint"]["strict_family_exact"], 5)
        self.assertEqual(out["pooled"]["joint"]["choice_ties"], 96)
        self.assertEqual(out["decision"], "reader-competency-pass")
        bad_band = score(*fixture(passes=(4, 8)))
        self.assertTrue(bad_band["criteria"]["joint_at_least_12_of_24"])
        self.assertFalse(bad_band["criteria"]["joint_at_least_5_of_12_in_each_stratum"])
        self.assertEqual(bad_band["decision"], "reader-competency-miss")

    def test_gate_separates_strict_accuracy_and_signed_margins(self):
        outcome = score(*fixture(passes=(6, 6), failing_margin=-2.))
        self.assertTrue(outcome["criteria"]["joint_at_least_12_of_24"])
        self.assertTrue(outcome["criteria"]["joint_at_least_5_of_12_in_each_stratum"])
        self.assertFalse(outcome["criteria"]["equal_stratum_interval_lower_positive"])
        self.assertEqual(outcome["signed_table_margin"]["equal_stratum_mean"], -.5)
        self.assertEqual(outcome["decision"], "reader-competency-miss")

    def test_unrestricted_and_conditional_are_reported_separately(self):
        owner, worker = fixture()
        original = next(row for row in owner["cases"][0]["views"]
                        if row["kind"] == "table" and row["worlds"] == ["original"])
        overwrite_record(worker, original["id"], top1_token_id=123)
        out = score(owner, worker)["pooled"]["original"]
        self.assertEqual(out["choice_exact"], 96)
        self.assertEqual(out["unrestricted_exact"], 95)
        self.assertEqual(out["unrestricted_off_label"], 1)
        self.assertEqual(out["same_choice_after_option_mirror"], 48)
        self.assertEqual(out["same_unrestricted_label_after_option_mirror"], 47)

    def test_one_world_or_mirror_failure_differs_from_joint_presence(self):
        owner, worker = fixture()
        original = next(row for row in owner["cases"][0]["views"]
                        if row["kind"] == "table" and row["worlds"] == ["original"])
        # Wrong A/B choice and cased correctly only in the other mirror.
        b = -1. if original["gold_token_by_world"]["original"] == 33 else 1.
        overwrite_record(worker, original["id"], b_logit=b, top1_token_id=32 if b < 0 else 33)
        out = score(owner, worker)["pooled"]
        self.assertEqual(out["original"]["strict_family_exact"], 23)
        self.assertEqual(out["swapped"]["strict_family_exact"], 24)
        self.assertEqual(out["joint"]["strict_family_exact"], 23)
        self.assertEqual(out["original"]["same_choice_after_option_mirror"], 47)

    def test_nonrepresented_logits_inconsistent_top_and_wrong_join_are_rejected(self):
        owner, worker = fixture()
        for adjust, match in (({"b_logit": .10}, "FP32"), ({"a_logit": float("nan")}, "invalid worker"),
                              ({"case_id": opaque("wrong fixture")}, "blind case join mismatch")):
            corrupt = deepcopy(worker)
            corrupt[0][0].update(adjust)
            with self.subTest(adjust=adjust), self.assertRaisesRegex(ValueError, match):
                score(owner, corrupt)
        corrupt = deepcopy(worker)
        corrupt[0][0]["top1_token_id"] = 32 if corrupt[0][0]["b_logit"] > 0 else 33
        with self.assertRaisesRegex(ValueError, "argmax contradicts"):
            score(owner, corrupt)

    def test_malformed_source_and_physical_neutral_are_rejected(self):
        owner, worker = fixture()
        corrupt = deepcopy(owner)
        candidate = next(row for row in corrupt["cases"][0]["views"] if row["kind"] == "shared_neutral")
        labels = candidate["gold_token_by_world"]
        labels["swapped"] = labels["original"]
        with self.assertRaisesRegex(ValueError, "neutral and table orientation"):
            score(corrupt, worker)
        corrupt = deepcopy(owner)
        corrupt["cases"][0]["views"][1]["id"] = corrupt["cases"][0]["views"][0]["id"]
        with self.assertRaisesRegex(ValueError, "duplicate owner view"):
            score(corrupt, worker)
        corrupt = deepcopy(owner)
        corrupt["protocol_sha256"] = opaque("invalid")
        with self.assertRaisesRegex(ValueError, "authority differs"):
            score(corrupt, worker)

    def test_incomplete_wrong_native_shard_and_unsorted_blind_rows(self):
        owner, worker = fixture()
        with self.assertRaisesRegex(ValueError, "unexpected blind record count"):
            score(owner, {**worker, 0: worker[0][1:]})
        corrupt = deepcopy(worker)
        corrupt[0], corrupt[1] = corrupt[1], corrupt[0]
        with self.assertRaisesRegex(ValueError, "wrong shard"):
            score(owner, corrupt)
        corrupt = deepcopy(worker)
        corrupt[0].reverse()
        with self.assertRaisesRegex(ValueError, "noncanonical wire order"):
            score(owner, corrupt)

    def test_bootstrap_against_independent_resample(self):
        out = score(*fixture(passes=(5, 7)))
        gen = np.random.Generator(np.random.PCG64(708311))
        v0, v1 = [np.array([1.] * n + [0.] * (12 - n)) for n in (5, 7)]
        g0 = v0[gen.integers(12, size=(20_000, 12))].mean(axis=1)
        g1 = v1[gen.integers(12, size=(20_000, 12))].mean(axis=1)
        self.assertEqual(out["signed_table_margin"]["pointwise_interval95"],
                         np.quantile((g0 + g1) / 2, [.025, .975]).tolist())
        self.assertEqual(out, score(*fixture(passes=(5, 7))))


if __name__ == "__main__":
    unittest.main()
